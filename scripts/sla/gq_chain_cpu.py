"""Exercise exact original guard ELF files with a nonintegrating bottom stub.

This uses no native UI/controller/world and cannot qualify native STOP behavior.
Private state copies and synthetic faults must never be used as new physics data.
"""
import argparse,json,os,subprocess
from pathlib import Path
from v91_runtime_audit import sha,write


def run(root,harness):
    output=root/'GQ/GUARD_CHAIN_CPU_01';assert not output.exists();output.mkdir(mode=0o700)
    case=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases/V92-DEV-F1-0-TEACHER')
    spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes())
    commands=json.loads((case/'native-01/PROCESS_COMMANDS.private.json').read_bytes())
    sim=next(x for x in commands if x['name']=='sim')
    original_preload=next(x.split('=',1)[1]for x in sim['argv']if x.startswith('LD_PRELOAD='))
    libs=[Path(x)for x in original_preload.split(':')]
    assert len(libs)==4 and libs[2]==Path(spec['outer_library'])and libs[3]==Path(spec['observer_library'])
    assert sha(libs[2])=='1d40b6c8c1060df9010f20cf6fe03bad62ac6ec9e0867e993a95a871108f375e'
    candidate=root/'GQ/G60_ISOLATED_CPU_01/task_actuation.so'
    proof=json.loads((candidate.parent/'ACTUAL.json').read_bytes());assert sha(candidate)==proof['candidate_library_SHA256']
    sample=None
    with(case/'native-01/physics.jsonl').open()as f:
        for line in f:
            row=json.loads(line)
            if(row.get('kind')=='sample'and row['sim_time_s']>=11.406-1e-9
               and not any(row[k]for k in ('joint_stop','illegal_contact','contact_stop'))):
                sample=row;break
    assert sample is not None
    state=output/'STATE.private.txt'
    state.write_text(' '.join(map(str,[len(sample['qpos']),len(sample['qvel']),len(sample['ctrl']),sample['sim_time_s'],
        *sample['qpos'],*sample['qvel'],*sample['ctrl']]))+'\n')
    build=json.loads((root/'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes())
    includes=[x for x in build['command']if x.startswith('-I')]
    mujoco=next(x for x in build['command']if x.endswith('/libmujoco.so'))
    rpaths=[x for x in build['command']if x.startswith('-Wl,-rpath,')]
    bottom=output/'bottom_stub.so';program=output/'guard_chain_harness'
    builds=[['g++','-std=c++17','-O2','-shared','-fPIC','-DGQ_BOTTOM_STUB',*includes,str(harness),'-o',str(bottom)],
        ['g++','-std=c++17','-O2',*includes,str(harness),mujoco,*rpaths,'-ldl','-o',str(program)]]
    for i,cmd in enumerate(builds):
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
        (output/f'BUILD_{i}.log').write_text(p.stdout+p.stderr);assert p.returncode==0,p.stderr
    model=Path(spec['model_path']);records={}
    scenarios=('open','close','expired_hold','invalid_low','invalid_high','nan_packet','future_packet',
        'stale_packet','reordered','actual_speed_left','actual_speed_right','outside_range_right')
    for variant in ('G40','G60'):
        records[variant]={};preload=list(libs)
        if variant=='G60':preload[2]=candidate
        preload.append(bottom)
        for scenario in scenarios:
            out=output/variant/scenario;out.mkdir(parents=True,mode=0o700)
            (out/'quota').write_text('500\n')
            (out/'quota_binding').write_text('GRTQUOTA2\nGQ_CHAIN_CPU\n'+'0'*64+'\nCPU_STUB_NOT_PHYSICS\n500\n1\n0\n')
            (out/'contact_armed').touch()
            # The original arming origin is reused byte-for-byte. No dynamics,
            # state repair, native startup or trajectory registration occurs.
            (out/'mobile_armed').write_bytes((case/'native-01/MOBILE_SAFETY_ARMED').read_bytes())
            env=dict(os.environ,LD_PRELOAD=':'.join(map(str,preload)),
                GR00T_TASK_GRIPPER_COMMAND=str(out/'command'),GR00T_TASK_STATE=str(out/'state'),
                GR00T_TASK_STEP_QUOTA=str(out/'quota'),GR00T_TASK_QUOTA_BINDING=str(out/'quota_binding'),
                GR00T_TASK_RUN_UUID='GQ_CHAIN_CPU',GR00T_TASK_CARD_SHA256='0'*64,
                GR00T_TASK_RESERVATION_ID='CPU_STUB_NOT_PHYSICS',GR00T_TASK_ERROR=str(out/'error'),
                MOBILE_SAFETY_BINDING=spec['mobile_safety_binding'],MOBILE_SAFETY_ARMED=str(out/'mobile_armed'),
                MOBILE_SAFETY_STOP=str(out/'mobile_stop'),MOBILE_SAFETY_TRACE=str(out/'mobile_trace'),
                MFREE_V6_SELECTED_COLOR='red',PI0288_PHYSICS_TRACE=str(out/'observer.jsonl'),
                PI0288_PHYSICS_CAP='500',PI0288_CONTACT_SAFETY_MARKER=str(out/'contact_armed'),
                WM02_INIT_TRACE=str(out/'init.trace'),GQ_LOADED_MAPS=str(out/'loaded_maps.private.txt'))
            p=subprocess.run([str(program),str(model),str(state),scenario],env=env,capture_output=True,text=True,timeout=15)
            (out/'STDOUT').write_text(p.stdout);(out/'STDERR').write_text(p.stderr)
            item=dict(exit_code=p.returncode)
            if p.returncode==0:
                item.update(json.loads(p.stdout));assert item['actual_MuJoCo_integrations']==0
                maps=(out/'loaded_maps.private.txt').read_text()
                item['all_expected_library_paths_in_CPU_process_map']=all(str(lib)in maps for lib in preload)
                assert item['all_expected_library_paths_in_CPU_process_map']
                assert item['observer_next']==str(bottom)and item['outer_next']==str(libs[3])
                item['errors']=(out/'error').read_text().splitlines()if(out/'error').exists()else[]
            records[variant][scenario]=item
    write(output/'ACTUAL.json',dict(status='EXACT_GUARD_ELF_CPU_INTERPOSITION_NOT_NATIVE_QUALIFICATION',
        original_library_SHA256={str(p):sha(p)for p in libs},candidate_SHA256=sha(candidate),
        harness_SHA256=sha(harness),bottom_stub_SHA256=sha(bottom),source_SHA256=sha(Path(__file__)),
        scene_SHA256=sha(model),archived_state_SHA256=sha(state),archived_state_time_s=sample['sim_time_s'],
        records=records,final_downstream_is_nonintegrating_stub=True,
        signal_handler='CPU_HARNESS_COUNTS_AND_RETURNS; NOT_ORIGINAL_NATIVE_GUI_HANDLER',
        original_native_GUI_and_controller_not_run=True,actual_native_STOP_zero_integration='NOT_TESTED',
        native_qualification=False,new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0))
    print(json.dumps({variant:{name:dict(exit_code=d['exit_code'],calls=d.get('calls'))for name,d in rr.items()}for variant,rr in records.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('harness',type=Path);run(**vars(p.parse_args()))
