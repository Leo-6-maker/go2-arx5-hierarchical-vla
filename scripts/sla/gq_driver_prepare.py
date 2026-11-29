"""Bind/rebuild original driver, isolate slew-only G60 and run CPU stubs.

This never invokes MuJoCo integration or a native world. Stub observations do
not establish physical qualification or whole-stack STOP behavior.
"""
import argparse,hashlib,json,os,pathlib,subprocess,difflib
from pathlib import Path
from v91_runtime_audit import sha,write


def run(root,harness):
    gq=root/'GQ';build=gq/'G40_BUILD_BINDING_01';proof=json.loads((build/'ACTUAL.json').read_text())
    assert proof['whole_ELF_exact']and proof['actual_original_library_SHA256']=='1d40b6c8c1060df9010f20cf6fe03bad62ac6ec9e0867e993a95a871108f375e'
    out=gq/'G60_ISOLATED_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    source=build/'task_actuation.cpp';old=source.read_text();needle='-.04*m->opt.timestep,.04*m->opt.timestep'
    assert old.count(needle)==1
    new=old.replace(needle,'-.06*m->opt.timestep,.06*m->opt.timestep')
    candidate=out/'task_actuation.cpp';candidate.write_text(new)
    diff=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='G40',tofile='G60'))
    (out/'SOURCE.diff').write_text(diff)
    argv=[str(candidate)if x==str(source)else(str(out/'task_actuation.so')if x==str(build/'task_actuation.so')else x)for x in proof['command']]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=120);(out/'BUILD.log').write_text(result.stdout+result.stderr)
    assert result.returncode==0,result.stderr
    include=[x for x in argv if x.startswith('-I')];links=[x for x in argv if x.endswith('.so')and x!=str(out/'task_actuation.so')]
    rpaths=[x for x in argv if x.startswith('-Wl,-rpath,')]
    model=Path('/var/tmp/sla-v6-core-uid2009-owned-20261118/sla-core-hopper-v1-geometries-20261121-01/population/CHV1-VAL-F1-G00/SCENE.private.mjb')
    results={};scenario_names=('open','close','expired_hold','outside_low','outside_high','nan_packet','inf_packet',
        'stale_packet','future_packet','expired_packet','reordered','actual_speed_left','actual_speed_right',
        'nonfinite_left','nonfinite_right','outside_actual_right')
    for name,src in [('G40',source),('G60',candidate)]:
        directory=out/name;directory.mkdir();program=directory/'driver_cpu_harness'
        command=['g++','-std=c++17','-O2',*include,'-DGQ_DRIVER_SOURCE="'+str(src)+'"',str(harness),*links,*rpaths,'-ldl','-o',str(program)]
        p=subprocess.run(command,capture_output=True,text=True,timeout=120);assert p.returncode==0,p.stderr
        items={}
        for scenario in scenario_names:
            case=directory/scenario;case.mkdir()
            (case/'quota').write_text('500\n')
            (case/'quota_binding').write_text('GRTQUOTA2\nGQ_CPU_ONLY\n'+'0'*64+'\nCPU_STUB_NOT_PHYSICS\n500\n1\n0\n')
            env=dict(os.environ,GR00T_TASK_GRIPPER_COMMAND=str(case/'command'),GR00T_TASK_STATE=str(case/'state'),
                GR00T_TASK_STEP_QUOTA=str(case/'quota'),GR00T_TASK_QUOTA_BINDING=str(case/'quota_binding'),
                GR00T_TASK_RUN_UUID='GQ_CPU_ONLY',GR00T_TASK_CARD_SHA256='0'*64,
                GR00T_TASK_RESERVATION_ID='CPU_STUB_NOT_PHYSICS',GR00T_TASK_ERROR=str(case/'error'))
            p=subprocess.run([str(program),str(model),scenario],env=env,capture_output=True,text=True,timeout=10)
            assert p.returncode==0,(name,scenario,p.stderr)
            d=json.loads(p.stdout);d['error']=(case/'error').read_text().splitlines()if(case/'error').exists()else[];items[scenario]=d
        for scenario in('open','close','expired_hold'):
            assert items[scenario]['signals']==0 and items[scenario]['stub_downstream_calls']==25
        expected=.022+(1 if name=='G60'else-1)*0. # Explicit same initial state.
        speed=.04 if name=='G40'else .06
        assert abs(items['open']['left_target_m']-(.022+speed*.05))<1e-12
        assert abs(items['close']['left_target_m']-(.022-speed*.05))<1e-12
        for scenario in scenario_names:
            assert items[scenario]['actual_physics_integrations']==0
            for key in('left_ctrl_N','right_ctrl_N'):
                if items[scenario][key]is not None:assert abs(items[scenario][key])<=8
        results[name]=items
    fault_parity={k:(results['G40'][k]['signals']==results['G60'][k]['signals']and results['G40'][k]['error']==results['G60'][k]['error'])for k in scenario_names}
    assert all(fault_parity.values())
    write(out/'ACTUAL.json',dict(status='SOURCE_BOUND_G40_G60_SLEW_ONLY_BUILD_AND_CPU_STUB_CHARACTERIZATION',
        original_library_SHA256=proof['actual_original_library_SHA256'],original_source_SHA256=sha(source),
        candidate_source_SHA256=sha(candidate),candidate_library_SHA256=sha(out/'task_actuation.so'),
        exact_single_source_replacement=[needle,'-.06*m->opt.timestep,.06*m->opt.timestep'],
        fixed_packet_working_range_m=[.002,.042],mechanical_range_expected_m=[0,.044],
        physical_velocity_stop_m_s=.25,motor_input_cap_N=8,PD_gains=[400,3],
        harness_SHA256=sha(harness),scene_SHA256=sha(model),results=results,
        existing_packet_fault_signal_semantics_preserved=fault_parity,
        driver_alone_not_whole_STOP_chain=True,
        post_signal_stub_calls_observed={v:{k:d['stub_downstream_calls']for k,d in items.items()if d['signals']and d['stub_downstream_calls']}for v,items in results.items()},
        driver_local_joint_range_guard='NOT_PRESENT_IN_BOUND_SOURCE; NEED_FULL_NATIVE_GUARD_BINDING',
        driver_local_contact_force_guard='NOT_PRESENT; 8N_MOTOR_CAP_IS_NOT_CONTACT_FORCE_CAP',
        real_native_STOP_zero_integration='NOT_TESTED_BY_THIS_STUB',
        candidate_native_admitted=False,physical_qualification=False,
        new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='GQ_ISOLATED_DRIVER_CPU_COMPLETE_NOT_NATIVE_PASS',candidate_SHA256=sha(out/'task_actuation.so'),
        fault_signal_parity=all(fault_parity.values()),driver_only_STOP_not_qualified=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('harness',type=Path);run(**vars(p.parse_args()))
