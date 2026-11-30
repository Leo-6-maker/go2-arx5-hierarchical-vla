"""Use the actual frozen MRT/bridge in a CPU-only buffer-race/observer test.

Synthetic trajectories are diagnostic inputs, not collected demonstrations or
physical tracking evidence. No MuJoCo/ROS node/solver/neural policy is started.
"""
import argparse,json,os,subprocess,time
from pathlib import Path
import numpy as np
from v91_controller_build import RECOVERY,execute
from v91_runtime_audit import sha,write,FROZEN

def run(root):
    out=root/'A0_CONTROLLER_CPU';out.mkdir(mode=0o700);start=time.monotonic()
    build=root/'A0_PASSIVE_OBSERVER_BUILD';proof=json.loads((build/'ACTUAL.json').read_bytes())
    assert proof['observer_disabled_complete_object_byte_exact']
    source=root/'CODE/v91_controller_cpu_harness.cpp'
    compile_spec=json.loads((RECOVERY/'compile_COMMAND.private.json').read_bytes())
    argv=list(compile_spec['argv']);argv[argv.index('-o')+1]=str(out/'HARNESS.o');argv[argv.index('-c')+1]=str(source)
    execute(argv,compile_spec['cwd'],out,'HARNESS_COMPILE',150)
    results={}
    for arm,obj in [('BASELINE',root/'A0_CONTROLLER_BUILD_R2/WbcBridgeCore.BASELINE.o'),('OBSERVER',build/'WbcBridgeCore.OBSERVED.o')]:
        link=json.loads((RECOVERY/'link_COMMAND.private.json').read_bytes());argv=[];inserted=False
        for a in link['argv']:
            if a.endswith('.o'):
                if not inserted:argv += [str(out/'HARNESS.o'),str(obj)];inserted=True
            else:argv.append('/opt/ros/jazzy/lib/libfastcdr.so.2.2.8'if a=='/opt/ros/jazzy/lib/libfastcdr.so.2.2.7'else a)
        argv[argv.index('-o')+1]=str(out/arm)
        execute(argv,link['cwd'],out,arm+'_LINK',60)
        env=dict(os.environ);env.pop('V91_SELECTED_TRACE',None)
        if arm=='OBSERVER':env['V91_SELECTED_TRACE']=str(out/'SELECTED_TRACE.jsonl')
        with(out/(arm+'.jsonl')).open('x')as so,(out/(arm+'.stderr')).open('x')as se:
            p=subprocess.run([str(out/arm),str(out/(arm+'.bin'))],stdout=so,stderr=se,env=env,timeout=30)
        assert p.returncode==0,(arm,p.returncode)
        rows=[json.loads(l)for l in(out/(arm+'.jsonl')).read_text().splitlines()]
        assert len(rows)==512
        results[arm]=dict(binary_sha256=sha(out/(arm+'.bin')),executable_sha256=sha(out/arm),core_object_sha256=sha(obj),
            valid=sum(r['ok']for r in rows),p50_evaluate_ns=float(np.median([r['evaluate_ns']for r in rows if r['ok']])),
            p99_evaluate_ns=float(np.quantile([r['evaluate_ns']for r in rows if r['ok']],.99)))
    baseline=[json.loads(l)for l in(out/'BASELINE.jsonl').read_text().splitlines()]
    observed=[json.loads(l)for l in(out/'OBSERVER.jsonl').read_text().splitlines()]
    assert all({k:v for k,v in a.items()if k!='evaluate_ns'}=={k:v for k,v in b.items()if k!='evaluate_ns'}for a,b in zip(baseline,observed))
    assert results['BASELINE']['binary_sha256']==results['OBSERVER']['binary_sha256']
    trace=[json.loads(l)for l in(out/'SELECTED_TRACE.jsonl').read_text().splitlines()]
    uses=[r for r in trace if r['event']=='POLICY_USED'];cmds=[r for r in trace if r['event']=='BRIDGE_COMMAND']
    valid=[r for r in observed if r['ok']];assert len(uses)==len(cmds)==len(valid)==256
    race=0
    for expected,use,cmd in zip(valid,uses,cmds):
        assert use['call']==cmd['call'] and use['dropped_before']==0
        assert abs(use['selected_target_states'][0][0]-expected['expected_used_marker'])<1e-14
        assert abs(use['solver_init_time_s']-expected['expected_used_marker'])<1e-14
        assert use['physics_tick']is None and use['solver_native_sequence']is None
        if expected['kind']in(1,6,7):
            assert expected['visualizer_marker']!=expected['expected_used_marker'];race+=1
    value=dict(status='REAL_FROZEN_CORE_SYNTHETIC_BUFFER_SWITCH_AND_COMMAND_BYTES_PASS_NOT_PHYSICAL_QUALIFICATION',
        plan_sha='4f8d815afabaf3d410cea78176c5cdb53d4a11c7',baseline_controller_sha256=FROZEN,
        code_sha256=sha(Path(__file__)),harness_sha256=sha(source),observer_build_proof_sha256=sha(build/'ACTUAL.json'),
        independent_cases=512,synthetic_valid_command_cases=256,invalid_or_idle_cases=256,
        before_Evaluate_publication_marker_is_stale_cases=race,direct_after_internal_update_reference_correct_cases=256,
        command_channel_bytes_equal=True,trace_complete_for_valid_cases=True,trace_sha256=sha(out/'SELECTED_TRACE.jsonl'),
        arms=results,timing_is_cpu_synthetic_only=True,real_time_deadline_qualified=False,
        native_selected_reference_evidence=False,physics_tick_and_wire_join_qualified=False,
        neural_model_forwards=0,optimizer_updates=0,physics_ticks=0,new_native_attempts=0,
        wall_seconds=time.monotonic()-start)
    write(out/'ACTUAL.json',value);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
