"""Malformed real-boundary derivatives must reject without mutating Teacher state."""
import argparse
import copy
import hashlib
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_cpu import load_teacher,packets_for
from v97_teacher_external_prefix import synchronize
from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
from go2arx5_vla.world_model.native_replay import forbid_integration
import mujoco


def signature(t):
    h=hashlib.sha256()
    for key in ['velocity','inner_velocity','angular_velocity','inner_angular_velocity']:
        h.update(np.asarray(getattr(t,key)).tobytes())
    h.update(repr((t.stage,t.handoff_step,t.close_start,t.last_committed_step)).encode())
    return h.hexdigest()


def run(root):
    case=root/'V97/D9_ENTRY_02/V97_D9_F1_FIT_01';native=case/'native-01';out=root/'V97/EXTERNAL_PREFIX_NEGATIVE_CPU_01'
    assert not out.exists()and read(case/'control/LEASE.json')['status']=='CLOSED'
    spec=read(case/'EXECUTION_SPEC.json');q=native/'g7-queries';m0=read(q/'0000/INPUT_META.private.json');m1=read(q/'0001/INPUT_META.private.json')
    meta=read(q/'0003/INPUT_META.private.json');consumed=read(q/'0002/QUERY_ACTUAL.private.json')
    packets=packets_for(native/'state.bin.journal',{m0['native_state_sha256'],m1['native_state_sha256']})
    module=load_teacher()
    with forbid_integration(mujoco)as effects:
        model=mujoco.MjModel.from_binary_path(spec['model_path']);reader=TwoObjectState(model,'blue')
        initial=reader.update(packets[m0['native_state_sha256']]);sample=reader.update(packets[m1['native_state_sha256']])
        teacher=module.EarlyTeacher(initial,initial,spec['mobile_condition'],spec['multitask_geometry'],'HOLD-blue',m0['previous_reference']['width_m'])
        with np.load(q/'0001/INPUT.npz')as f:reference=f['accepted_reference_TCP'].copy()
        import json
        commands=[json.loads(x)for x in(native/'COMMANDS.private.jsonl').read_text().splitlines()]
        base=next(np.asarray(e['poses'][0][7:])for x in commands if x.get('phase')=='installed'for e in x['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
        teacher,program,_,_=module.checked_plan(teacher,sample,reference,m1['previous_reference'],base);teacher.commit(program,6203)
    assert not effects
    fixtures=[
        ('incomplete_P10',lambda t,m,c:c.update(full_P10=False)),
        ('nine_ACKs',lambda t,m,c:c.update(confirmed_atoms=9)),
        ('missing_interval',lambda t,m,c:c['confirmed_intervals'].pop()),
        ('wrong_complete_clock',lambda t,m,c:c.update(terminal_native_step=6454)),
        ('ACK_gap',lambda t,m,c:c['confirmed_intervals'][-1].update(native_start_step=0)),
        ('unaccepted_knot',lambda t,m,c:c['confirmed_intervals'][-1]['accepted_boundary'].update(exact_receiver_knot=False)),
        ('unpaused_clock',lambda t,m,c:m['pause_after'].update(clock_paused=False)),
        ('running_clock',lambda t,m,c:m['pause_before'].update(running=True)),
        ('stale_pause_clock',lambda t,m,c:m['pause_before'].update(step=1)),
        ('no_full_H40',lambda t,m,c:c.update(full_H40_compiled=False)),
        ('mismatched_previous_width',lambda t,m,c:m['previous_reference'].update(width_m=.002)),
        ('nonfinite_previous_width',lambda t,m,c:m['previous_reference'].update(width_m=float('nan'))),
        ('nonfinite_emitted_width',lambda t,m,c:c['confirmed_intervals'][-1].update(emitted_gripper_width_m=float('nan'))),
        ('stale_Teacher_commit',lambda t,m,c:setattr(t,'last_committed_step',5703)),
        ('inflight_Teacher_preview',lambda t,m,c:setattr(t,'pending',('unexecuted',6203,[]))),
        ('nonfinite_accepted_position',lambda t,m,c:c['confirmed_intervals'][-1]['accepted_boundary']['accepted_pose7'].__setitem__(0,float('nan'))),
        ('zero_accepted_quaternion',lambda t,m,c:c['confirmed_intervals'][-1]['accepted_boundary']['accepted_pose7'].__setitem__(slice(3,7),[0.,0.,0.,0.])),
    ]
    results=[]
    for name,mutate in fixtures:
        t=copy.deepcopy(teacher);m=copy.deepcopy(meta);c=copy.deepcopy(consumed);mutate(t,m,c);before=signature(t)
        try:synchronize(t,m,c)
        except (ValueError,AssertionError,KeyError)as error:
            assert signature(t)==before,name+' MUTATED_STATE_BEFORE_REJECTION'
            results.append(dict(fixture=name,rejected=True,state_unchanged=True,error_type=type(error).__name__))
        else:raise AssertionError('INVALID_EXTERNAL_CONSUMPTION_ADMITTED:'+name)
    t=copy.deepcopy(teacher);old=(t.stage,t.handoff_step,t.close_start)
    result=synchronize(t,meta,consumed)
    assert t.last_committed_step==6453 and old==(t.stage,t.handoff_step,t.close_start)and t.pending is None
    out.mkdir(mode=0o700)
    write(out/'PUBLIC_ACTUAL.json',dict(schema='V97_EXTERNAL_PREFIX_MALFORMED_BOUNDARY_CPU_ACTUAL',client_date_sgt='2026-12-01',
        rejected_unchanged_fixtures=results,valid_real_boundary_clock_6203_to6453=True,
        phase_handoff_grip_clock_preserved=True,zero_unexecuted_Teacher_commit_calls=True,
        NaN_width_comparison_hole_closed=True,finite_kinematics_checked_before_Teacher_mutation=True,
        new_model_calls=0,physics_ticks=0,optimizer_updates=0,native_qualification=False,
        scope_successor_not_granted=True,source_SHA256=sha(Path(__file__)),
        synchronizer_SHA256=sha(Path(__file__).parent/'v97_teacher_external_prefix.py'),
        boundary_SHA256=sha(Path(__file__).parent/'v97_d9_boundary.py')))
    print('V97_EXTERNAL_PREFIX',len(results),'NEGATIVES_REJECT_WITHOUT_STATE_MUTATION_VALID_REAL_BOUNDARY_PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
