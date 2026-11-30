"""Qualify read-only step instrumentation around exact guard libraries on CPU."""
import argparse,json,os,subprocess
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from gq_stop_latch_prepare import setup_case
from gq_step_trace import pairs


def run(root,source):
    out=root/'GQ/STEP_OBSERVER_CPU_03';assert not out.exists();out.mkdir(mode=0o700)
    proof=json.loads((root/'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes())
    includes=[x for x in proof['command']if x.startswith('-I')]
    library=out/'gq_step_observer.so'
    argv=['g++','-std=c++17','-O2','-shared','-fPIC',*includes,str(source),'-ldl','-o',str(library)]
    p=subprocess.run(argv,capture_output=True,text=True,timeout=120);assert p.returncode==0,p.stderr
    original=root/'GQ/GUARD_CHAIN_CPU_01';base=json.loads((original/'ACTUAL.json').read_bytes())
    old=json.loads((root/'GQ/STOP_LATCH_CHAIN_CPU_02/ACTUAL.json').read_bytes())
    libs=[Path(x)for x in base['original_library_SHA256']]
    for path in libs:assert sha(path)==base['original_library_SHA256'][str(path)]
    case=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases/V92-DEV-F1-0-TEACHER')
    spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());results={}
    for variant,rows in old['results'].items():
        results[variant]={};driver=root/'GQ/STOP_LATCH_PREPARATION_02'/variant/'task_actuation.so'
        preload=[library,*libs];preload[3]=driver;preload.append(original/'bottom_stub.so')
        for name,reference in rows.items():
            folder=out/variant/name;env=setup_case(folder)
            (folder/'contact_armed').touch();(folder/'mobile_armed').write_bytes((case/'native-01/MOBILE_SAFETY_ARMED').read_bytes())
            env.update(LD_PRELOAD=':'.join(map(str,preload)),MOBILE_SAFETY_BINDING=spec['mobile_safety_binding'],
                MOBILE_SAFETY_ARMED=str(folder/'mobile_armed'),MOBILE_SAFETY_STOP=str(folder/'mobile_stop'),MOBILE_SAFETY_TRACE=str(folder/'mobile_trace'),
                MFREE_V6_SELECTED_COLOR='red',PI0288_PHYSICS_TRACE=str(folder/'observer.jsonl'),PI0288_PHYSICS_CAP='500',
                PI0288_CONTACT_SAFETY_MARKER=str(folder/'contact_armed'),WM02_INIT_TRACE=str(folder/'init.trace'),
                GQ_LOADED_MAPS=str(folder/'maps.private.txt'),GQ_STEP_TRACE=str(folder/'steps.private.bin'),GQ_SIGNAL_IDENTITY=str(folder/'signal.private.tsv'))
            p=subprocess.run([str(original/'guard_chain_harness'),spec['model_path'],str(original/'STATE.private.txt'),name],
                env=env,capture_output=True,text=True,timeout=15);assert p.returncode==0,p.stderr
            row=json.loads(p.stdout);assert row['calls']==reference['calls']
            maps=(folder/'maps.private.txt').read_text();assert all(str(path)in maps for path in preload)
            events=list(pairs(folder/'steps.private.bin'));assert len(events)==4
            differences=[]
            for (before,after),call in zip(events,row['calls'],strict=True):
                assert before['q'].shape==(41,)and before['v'].shape==(38,)and before['ctrl'].shape==(20,)
                assert after['actual_steps']==call['bottom_stub_calls']
                assert abs(after['time']-call['synthetic_time_s'])<1e-12
                assert before['handler']==after['handler']
                # Synthetic bottom only moves time; state observation must not
                # change q/v, even on the range-guard fault.
                assert np.array_equal(before['q'],after['q'])and np.array_equal(before['v'],after['v'])
                differences.append(float(np.max(abs(after['ctrl']-before['ctrl']))))
            if name=='reordered':
                assert max(differences[1:])==0
            elif name not in ('open','close','expired_hold','outside_range_right'):
                assert max(differences)==0
            results[variant][name]=dict(before_after_pairs=4,original_call_results_exact=True,
                step_trace_SHA256=sha(folder/'steps.private.bin'),signal_identity_SHA256=sha(folder/'signal.private.tsv'),
                actual_step_counter_matches_bottom_stub=True,maximum_ctrl_change_per_attempt=differences,
                physics_integrations=0)
    write(out/'ACTUAL.json',dict(status='READ_ONLY_STEP_AND_SIGACTION_OBSERVER_CPU_CHAIN_PASS_NOT_NATIVE',
        library_SHA256=sha(library),source_SHA256=sha(source),parser_SHA256=sha(Path(__file__).with_name('gq_step_trace.py')),
        worker_SHA256=sha(Path(__file__)),record_bytes=864,records_per_completed_attempt=2,
        no_state_control_signal_handler_or_reference_mutation=True,all24_CPU_call_results_exact_without_observer=True,
        pre_step_driver_fault_ctrl_and_state_unchanged=True,actual_runtime_sigaction_and_native_counter_pending=True,
        first_checker_interruption_preserved='REORDERED_HAS_ONE_VALID_CONTROL_UPDATE_BEFORE_FAULT; R1_NOT_A_NATIVE_ATTEMPT',
        original_R2_observed_defect='R1_DRIVER_PARTIAL_LEFT_CTRL_WRITE_BEFORE_RIGHT_SPEED_FAULT; R2_DRIVER_PREVALIDATES_BOTH_FIRST',
        results=results,new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0))
    print(json.dumps(dict(status='STEP_OBSERVER_CPU_CHAIN_PASS',variants=2,cases_each=12,
        original_results_exact=True,record_bytes=864,new_physics_ticks=0,library_SHA256=sha(library))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('source',type=Path);run(**vars(p.parse_args()))
