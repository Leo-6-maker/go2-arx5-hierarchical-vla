"""Prepare a separately named fail-closed driver proposal; never deploy it.

The speed-only G40/G60 results remain immutable. This additional negative-path
factor needs an execution-contract amendment before any native use.
"""
import argparse,difflib,json,os,subprocess
from pathlib import Path
from v91_runtime_audit import sha,write


def setup_case(path):
    path.mkdir(parents=True,mode=0o700)
    (path/'quota').write_text('500\n')
    (path/'quota_binding').write_text('GRTQUOTA2\nGQ_STOP_CPU\n'+'0'*64+'\nCPU_STUB_NOT_PHYSICS\n500\n1\n0\n')
    return dict(os.environ,GR00T_TASK_GRIPPER_COMMAND=str(path/'command'),GR00T_TASK_STATE=str(path/'state'),
        GR00T_TASK_STEP_QUOTA=str(path/'quota'),GR00T_TASK_QUOTA_BINDING=str(path/'quota_binding'),
        GR00T_TASK_RUN_UUID='GQ_STOP_CPU',GR00T_TASK_CARD_SHA256='0'*64,
        GR00T_TASK_RESERVATION_ID='CPU_STUB_NOT_PHYSICS',GR00T_TASK_ERROR=str(path/'error'))


def run(root,recovery_harness,normal_harness):
    output=root/'GQ/STOP_LATCH_PREPARATION_02';assert not output.exists();output.mkdir(mode=0o700)
    proof=json.loads((root/'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes())
    assert proof['whole_ELF_exact']
    old_path=root/'GQ/G40_BUILD_BINDING_01/task_actuation.cpp';original=old_path.read_text()
    assert sha(old_path)=='0d64f75138775db6ce5d3223f3bd43b677b7906563241ac734be656793881762'
    edits=[('bool initialized=false,has_command=false;','bool initialized=false,has_command=false;\nbool gq_fault_latched=false;'),
        ('void fail(const char* reason) {','void fail(const char* reason) {\n gq_fault_latched=true;'),
        ('extern "C" void mj_step(const mjModel* m,mjData* d) {','extern "C" void mj_step(const mjModel* m,mjData* d) {\n if(gq_fault_latched)return;'),
        (' const auto limit=quota();',' const auto limit=quota();\n if(gq_fault_latched)return;'),
        (' read_command(d);',
         ' // Validate both actual fingers before accepting a new packet or writing either control.\n'
         ' for(int i=0;i<2;++i) {\n'
         '  double q=d->qpos[m->jnt_qposadr[joint[i]]],dq=d->qvel[m->jnt_dofadr[joint[i]]];\n'
         '  if(!std::isfinite(q) || !std::isfinite(dq) || std::abs(dq)>.25) {fail("GRIPPER_FINITE_SPEED_SAFETY");return;}\n'
         ' }\n'
         ' read_command(d);\n if(gq_fault_latched)return;')]
    revised=original
    for before,after in edits:
        assert revised.count(before)==1,before;revised=revised.replace(before,after)
    (output/'NEGATIVE_PATH_ONLY.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),revised.splitlines(True),fromfile='G40_ORIGINAL',tofile='G40_STOP_LATCH_PROPOSAL')))
    command=proof['command'];includes=[x for x in command if x.startswith('-I')]
    links=[x for x in command if x.endswith('.so')and x!=str(old_path.with_suffix('.so'))]
    rpaths=[x for x in command if x.startswith('-Wl,-rpath,')]
    model=Path('/var/tmp/sla-v6-core-uid2009-owned-20261118/sla-core-hopper-v1-geometries-20261121-01/population/CHV1-VAL-F1-G00/SCENE.private.mjb')
    archived=json.loads((root/'GQ/G60_ISOLATED_CPU_01/ACTUAL.json').read_bytes())
    faults=('invalid_low','invalid_high','nan_packet','inf_packet','stale_packet','future_packet','expired_packet',
        'overlong_expiry','first_seq_bad','reordered','actual_speed_left','actual_speed_right','nonfinite_left','nonfinite_right','nonfinite_velocity','invalid_quota')
    sources=dict(G40_ORIGINAL=old_path,G60_ORIGINAL=root/'GQ/G60_ISOLATED_CPU_01/task_actuation.cpp')
    variants={}
    for name,text in [('G40_STOP_LATCH',revised),('G60_STOP_LATCH',revised.replace('-.04*m->opt.timestep,.04*m->opt.timestep','-.06*m->opt.timestep,.06*m->opt.timestep'))]:
        directory=output/name;directory.mkdir();source=directory/'task_actuation.cpp';source.write_text(text)
        library=directory/'task_actuation.so'
        argv=[str(source)if x==str(old_path)else str(library)if x==str(old_path.with_suffix('.so'))else x for x in command]
        p=subprocess.run(argv,capture_output=True,text=True,timeout=120);(directory/'BUILD.log').write_text(p.stdout+p.stderr);assert p.returncode==0,p.stderr
        sources[name]=source;variants[name]=dict(source_SHA256=sha(source),library_SHA256=sha(library))
    recovery={};normal={}
    for name,source in sources.items():
        directory=output/name;directory.mkdir(exist_ok=True)
        program=directory/'recovery_harness'
        argv=['g++','-std=c++17','-O2',*includes,'-DGQ_DRIVER_SOURCE="'+str(source)+'"',str(recovery_harness),*links,*rpaths,'-ldl','-o',str(program)]
        p=subprocess.run(argv,capture_output=True,text=True,timeout=120);assert p.returncode==0,p.stderr
        recovery[name]={}
        for fault in faults:
            case=directory/('recovery_'+fault);env=setup_case(case)
            p=subprocess.run([str(program),str(model),fault],env=env,capture_output=True,text=True,timeout=10);assert p.returncode==0,p.stderr
            d=json.loads(p.stdout);d['error']=(case/'error').read_text().splitlines()if(case/'error').exists()else[]
            assert d['signals_at_fault']>=1 and d['actual_physics_integrations']==0
            if name.endswith('STOP_LATCH'):
                assert d['downstream_calls_after_fault_entry']==0 and d['signals_after_input_repair']==d['signals_at_fault']
                assert d['max_abs_ctrl_change_at_fault']==0 and not d['command_accepted_during_fault_entry']
            else:assert d['calls_after_input_repair']>d['calls_before_fault']
            recovery[name][fault]=d
        if not name.endswith('STOP_LATCH'):continue
        program=directory/'normal_harness'
        argv=['g++','-std=c++17','-O2',*includes,'-DGQ_DRIVER_SOURCE="'+str(source)+'"',str(normal_harness),*links,*rpaths,'-ldl','-o',str(program)]
        p=subprocess.run(argv,capture_output=True,text=True,timeout=120);assert p.returncode==0,p.stderr
        normal[name]={};base='G40'if name.startswith('G40')else'G60'
        for scenario in ('open','close','expired_hold'):
            case=directory/('normal_'+scenario);env=setup_case(case)
            p=subprocess.run([str(program),str(model),scenario],env=env,capture_output=True,text=True,timeout=10);assert p.returncode==0,p.stderr
            d=json.loads(p.stdout);expected=dict(archived['results'][base][scenario]);expected.pop('error')
            assert d==expected,(name,scenario,d,expected);normal[name][scenario]=d
    for name in ('G40_STOP_LATCH','G60_STOP_LATCH'):
        base=name.replace('_STOP_LATCH','_ORIGINAL')
        assert all(recovery[name][f]['error'][0]==recovery[base][f]['error'][0]for f in faults)
    write(output/'ACTUAL.json',dict(status='ISOLATED_NEGATIVE_PATH_FAIL_CLOSED_PROPOSAL_CPU_PASS_NOT_NATIVE_ADMITTED',
        original_driver_source_SHA256=sha(old_path),original_driver_library_SHA256=proof['actual_original_library_SHA256'],
        variants=variants,source_replacements=edits,normal_source_bound_CPU_outputs_exact=normal,
        fault_then_repaired_input_recovery=recovery,all16_fault_entries_blocked_and_latched_each_candidate=True,
        original_first_fault_reason_preserved=True,all_normal_controls_targets_and_timestamps_exact=True,
        both_fingers_prevalidated_before_packet_acceptance_or_any_motor_write=True,
        previous_proposal_retained='R1_BLOCKED_BY_READ_ONLY_OBSERVER_RIGHT_FINGER_FAULT_PARTIAL_LEFT_CTRL_WRITE; NO_NATIVE_START',
        motor_physics_position_velocity_caps_and_PD_unchanged=True,
        same_negative_path_fix_for_both_speeds=True,new_factor_separate_from_GQ_speed_only=True,
        native_use_requires_explicit_contract_amendment=True,default_G40_and_original_G60_unchanged=True,
        new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__)),recovery_harness_SHA256=sha(recovery_harness),normal_harness_SHA256=sha(normal_harness)))
    print(json.dumps(dict(status='STOP_LATCH_CPU_PROPOSAL_READY_NOT_DEPLOYED',variants=variants,
        faults_per_variant=len(faults),normal_parity_scenarios=3,physics_ticks=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('recovery_harness',type=Path);p.add_argument('normal_harness',type=Path);run(**vars(p.parse_args()))
