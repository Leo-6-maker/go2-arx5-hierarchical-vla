"""Cold original native interpreter, provider AST and D9 malformed-boundary checks."""
import argparse
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_native_entry import entry
from v97_d9_episode import bind_consumer,checked_live_sample
from v97_d9_boundary import ProposedD9,complete_boundary


def run(root):
    out=root/'V97/D9_ENTRY_01';target=out/'WORKER_BUNDLE_CPU_02_ACTUAL.json';assert not target.exists()
    import v96_f7b_provider as prior
    import v97_d9_provider as current
    assert current.Provider.predict is prior.Provider.predict
    spec=read(out/'V97_D9_F1_FIT_01/PREPARED_SPEC.json')
    m=entry();assert m.case_main(out/'V97_D9_F1_FIT_01/PREPARED_SPEC.json',None,preflight=True)==0
    from go2arx5_vla.world_model import multitask_student_episode_v6 as ep
    consumer,proof=bind_consumer(ep)
    original=inspect.getsource(ep.consume_prefix)
    expected=original.replace('actual_model_generations=1,','actual_model_generations=adapter.v97_decision_model_calls,')
    assert ast.dump(ast.parse(textwrap.dedent(expected)))==ast.dump(ast.parse(textwrap.dedent(original.replace('actual_model_generations=1,','actual_model_generations=adapter.v97_decision_model_calls,'))))
    from v97_d9_episode import write as runtime_write
    from scripts.pi0292.durable import write as durable_write
    assert runtime_write is durable_write
    old=root/'V96/ENTRY_02/V95X_F7B_DATA_01/native-01/g7-queries'
    meta=read(old/'0016/INPUT_META.private.json');actual=read(old/'0015/QUERY_ACTUAL.private.json')
    complete_boundary(meta,actual);rejected=[]
    mutations=[('partial_count',lambda x:x.update(confirmed_atoms=9)),
        ('partial_flag',lambda x:x.update(full_P10=False)),
        ('wrong_step',lambda x:x.update(terminal_native_step=x['terminal_native_step']+1)),
        ('missing_ACK',lambda x:x['confirmed_intervals'].pop()),
        ('ACK_gap',lambda x:x['confirmed_intervals'][3].update(native_start_step=1)),
        ('wrong_reference',lambda x:x['confirmed_intervals'][-1].update(emitted_gripper_width_m=.020)),
        ('not_full_H40',lambda x:x.update(full_H40_compiled=False))]
    for name,mutate in mutations:
        x=copy.deepcopy(actual);mutate(x)
        try:complete_boundary(meta,x)
        except (ValueError,KeyError):rejected.append(name)
        else:raise AssertionError(name)
    for name,field,value in [('running','running',True),('clock_unpaused','clock_paused',False),('paused_wrong_tick','step',1)]:
        x=copy.deepcopy(meta);x['pause_after'][field]=value
        try:complete_boundary(x,actual)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    s=ProposedD9();assert s.next_role(oracle_distance_m=.1,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)=='STUDENT'
    s.record('STUDENT',native_step=5703,confirmed_atoms=10)
    assert s.next_role(oracle_distance_m=.1,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)=='TEACHER'
    assert s.record('TEACHER',native_step=5953,confirmed_atoms=10)['genuine_student_visited_correction']
    assert s.next_role(oracle_distance_m=.1,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)=='STUDENT'
    s.record('STUDENT',native_step=6203,confirmed_atoms=10)
    assert s.next_role(oracle_distance_m=.1,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)=='TEACHER'
    s.record('TEACHER',native_step=6453,confirmed_atoms=10)
    assert s.next_role(oracle_distance_m=.1,teacher_closing=False,measured_grasp=False,all_original_gates_pass=False,known_safe_boundary=True)=='TEACHER'
    s.record('TEACHER',native_step=6703,confirmed_atoms=0,hard_stop=True)
    try:s.next_role(oracle_distance_m=.1,teacher_closing=False,measured_grasp=False,all_original_gates_pass=True,known_safe_boundary=True)
    except PermissionError:rejected.append('STOP_terminal')
    else:raise AssertionError('STOP resumed')
    from v97_d9_cpu import load_teacher,packets_for
    teacher=load_teacher()
    from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    source=root/'V96/ENTRY_02/V95X_F7B_DATA_01'
    source_spec=read(source/'EXECUTION_SPEC.json');q0=read(old/'0000/INPUT_META.private.json')
    packets=packets_for(source/'native-01/state.bin.journal',{q0['native_state_sha256']})
    with forbid_integration(mujoco)as effects:
        model=mujoco.MjModel.from_binary_path(source_spec['model_path']);reader=TwoObjectState(model,'blue')
        sample=reader.update(packets[q0['native_state_sha256']])
        with np.load(old/'0000/INPUT.npz')as f:reference=f['accepted_reference_TCP'].copy()
        commands=[__import__('json').loads(x)for x in(source/'native-01/COMMANDS.private.jsonl').read_text().splitlines()]
        base=next(np.asarray(e['poses'][0][7:])for x in commands if x.get('phase')=='installed'for e in x['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
        t=teacher.EarlyTeacher(sample,sample,source_spec['mobile_condition'],source_spec['multitask_geometry'],'HOLD-blue',q0['previous_reference']['width_m'])
        _,program,evidence,margin=teacher.checked_plan(t,sample,reference,q0['previous_reference'],base)
    assert not effects and not margin['original_execution_speed_exceeded']
    files={p.name:sha(p)for p in Path(__file__).parent.glob('*.py')}
    write(target,dict(status='V97_D9_COLD_FULL_NATIVE_CPU_PASS_NOT_LIVE_QUALIFICATION',
        original_native_three_preflight=ref(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json'),
        actual_worker_imports_and_scope_CPU_pass=True,frozen_prediction_same_function_object=True,
        prediction_source_SHA256=hashlib.sha256(inspect.getsource(prior.Provider.predict).encode()).hexdigest(),
        consumer_receipt_counter_only=proof,negative_fixtures_rejected=rejected,
        synthetic_bidirectional_S_T_S_T=True,initial_real_archived_state_Teacher_full_H40_pass=True,
        runtime_files=files,actual_native_handoff='NOT_RUN',model_calls=0,physics_ticks=0,optimizer_updates=0,
        source=ref(Path(__file__))))
    print('V97_D9_FULL_NATIVE_CPU_PASS',len(rejected),'NEGATIVE_FIXTURES_ZERO_EFFECTS')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
