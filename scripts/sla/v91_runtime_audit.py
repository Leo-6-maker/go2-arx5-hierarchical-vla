"""Read exact most-recent closed native executors, current files and interfaces.

No simulator/controller launch, physics, policy or optimizer. A historical
loaded-map proves that historical run, never an active controller today.
"""
import argparse,datetime,hashlib,json,os,subprocess
from pathlib import Path

PLAN='4f8d815afabaf3d410cea78176c5cdb53d4a11c7'
WORK=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01')
BASE=Path('/var/cache/users/liuyu-nfs/Projects/go2-arx5/executor-candidates/wbc-mujoco-6dd13098/wbc_mujoco_minimal')
CASE=WORK/'V7-D1-EARLY-NATIVE-03/V7_D1_EARLY_TRAIN_19'
FROZEN='9e8ce46837d09bc39ae04d4b49f1ce4dd8c8c2d31bea39eac56c5806d108c1f3'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())

def command(argv):
    r=subprocess.run(argv,capture_output=True,text=True,timeout=45)
    return dict(argv=argv,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)

def run(root):
    out=root/'A0_RUNTIME';out.mkdir(mode=0o700);s=json.loads((CASE/'EXECUTION_SPEC.json').read_bytes())
    lease=json.loads((CASE/'control/LEASE.json').read_bytes());assert lease['status']=='CLOSED'
    assert sha(CASE/'EXECUTION_SPEC.json')==lease['spec_sha256']
    loaded=json.loads((CASE/'native-01/LOADED_EXECUTOR_00.private.json').read_bytes())
    rows=[]
    for path,expected in s['frozen_files'].items():
        p=Path(path);current=sha(p)if p.is_file()else None
        rows.append(dict(path=path,expected_sha256=expected,current_sha256=current,current_match=current==expected))
    assert all(r['current_match']for r in rows),'Original frozen runtime members changed'
    controller=Path(s['controller_binary']);assert sha(controller)==FROZEN
    loaded_rows=[]
    for actor,value in loaded.items():
        p=Path(value['executable']);current=sha(p)
        assert current==value['executable_sha256']
        loaded_rows.append(dict(actor=actor,historical_pid=value['pid'],executable=str(p),current_sha256=current,
            original_loaded_files=value.get('loaded_files_sha256',{}),current_live_process_claimed=False))
    nm=command(['nm','-DC',str(controller)]);assert nm['returncode']==0
    symbols=[l for l in nm['stdout'].splitlines()if any(x in l for x in('MRT_BASE::updatePolicy','MRT_BASE::evaluatePolicy','MRT_BASE::getCommand','MRT_BASE::getPolicy','WbcBridgeCore::Evaluate'))]
    mangled=command(['nm','-D',str(controller)])
    symbol=next(l.split()[-1]for l in mangled['stdout'].splitlines()if'WbcBridgeCore8Evaluate'in l)
    disasm=command(['objdump','-dC','--disassemble='+symbol,str(controller)])
    # objdump -C may require the demangled spelling for its selector.
    if 'call'not in disasm['stdout']:
        disasm=command(['objdump','-d','--disassemble='+symbol,str(controller)])
    assert disasm['returncode']==0 and'updatePolicy'in disasm['stdout']
    (out/'FROZEN_EVALUATE_DISASSEMBLY.txt').open('x').write(disasm['stdout'])
    source_rows=[]
    paths=[BASE/'src/ctrl/go2_x5_ocs2/src/WbcBridgeCore.cpp',BASE/'src/ctrl/go2_x5_ocs2/include/wbc_bridge/wbc_bridge_core.hpp',
        BASE/'src/ctrl/ocs2_ros2/mpc/ocs2_mpc/src/MRT_BASE.cpp',BASE/'src/ctrl/ocs2_ros2/mpc/ocs2_mpc/include/ocs2_mpc/MRT_BASE.h']
    for p in paths:
        text=p.read_text();selected=[dict(line=i+1,text=l.strip())for i,l in enumerate(text.splitlines())if any(t in l for t in('updatePolicy','evaluatePolicy','getCommand','getPolicy','activeCommandPtr_','activePrimalSolutionPtr_','policy_time','arm_q_cmd'))]
        source_rows.append(dict(path=str(p),sha256=sha(p),lines=selected,source_is_not_automatically_running_version=True))
    fields={}
    for name in('control.jsonl','MOBILE_SAMPLES.private.jsonl','COMMANDS.private.jsonl','ROS_CONSUMPTION.private.jsonl','planner.jsonl'):
        p=CASE/'native-01'/name
        if p.exists():
            with p.open()as f:
                first=json.loads(next(f))
            fields[name]=dict(sha256=sha(p),first_record_fields=sorted(first),first_record=first if name=='control.jsonl'else None)
    processes=[];errors=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if any(t in cmd for t in('rl_sim_mujoco','go2_x5_ocs2_node','mobile_manipulator_mpc_node')):
                if p.name!=str(os.getpid()):processes.append(dict(pid=int(p.name),command=cmd[:600]))
        except PermissionError as e:errors.append(dict(pid=p.name,error=type(e).__name__))
        except(FileNotFoundError,ProcessLookupError):pass
    root_current=BASE/'install/lib/go2_x5_ocs2/go2_x5_ocs2_node'
    value=dict(status='CURRENT_FROZEN_RUNTIME_AND_HISTORICAL_LOADED_MAP_READBACK_NOT_LIVE_OBSERVER_QUALIFICATION',
        plan_sha=PLAN,time_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        code_sha256=sha(Path(__file__)),last_closed_case=str(CASE),case_spec_sha256=sha(CASE/'EXECUTION_SPEC.json'),
        frozen_runtime=rows,historical_loaded_processes=loaded_rows,
        default_installed_controller=dict(path=str(root_current),sha256=sha(root_current),equals_campaign_frozen=sha(root_current)==FROZEN),
        symbols=symbols,Evaluate_disassembly_sha256=sha(out/'FROZEN_EVALUATE_DISASSEMBLY.txt'),
        frozen_Evaluate_direct_updatePolicy_call_present=True,source_interfaces=source_rows,archive_observables=fields,
        observed_own_live_native_processes=processes,proc_access_errors=errors,
        direct_controller_selected_reference='MISSING_IN_HISTORICAL_TRACES',direct_solution_policy_ID='MISSING',
        exact_PD_axis_mapping='UNVERIFIED_NEEDS_ACTUATOR_JOINT_MAP',
        next_step='ISOLATED_ORIGINAL_RELINK_AND_SOURCE_OBJECT_EQUIVALENCE_BEFORE_PASSIVE_HOOK',
        no_synthetic_selected_fields=True,baseline_controller_bytes_changed=False,
        new_physics_ticks=0,new_native_attempts=0,new_model_calls=0,new_optimizer_updates=0)
    write(out/'ACTUAL.json',value);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
