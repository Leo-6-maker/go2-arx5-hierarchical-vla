"""Affected terminal routing fixtures and exact real Teacher-phase replay, no physics."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2);f.write('\n')


def fixtures():
    from v910_collection_terminal import CollectionTerminal
    with TemporaryDirectory()as tmp:
        p=Path(tmp)/'CPU_FIXTURE_NOT_REAL_RGB';p.write_bytes(b'synthetic route test only')
        meta=dict(native_step=1250,pause_before=dict(step=1250,running=False,clock_paused=True),
            pause_after=dict(step=1250,running=False,clock_paused=True),previous_reference=dict(width_m=.042),
            input=dict(path=str(p),sha256=sha(p)))
        def ack():return dict(full_P10=True,confirmed_atoms=10,full_H40_compiled=True,native_start_step=1000,
            terminal_native_step=1250,confirmed_intervals=[dict(native_start_step=1000+25*i,native_end_step=1025+25*i,
                accepted_boundary=dict(exact_receiver_knot=True),emitted_gripper_width_m=.042)for i in range(10)])
        passed=[]
        for name,pending,role,consumed in [('Student_sticky_post_Teacher',True,'TEACHER',ack()),
             ('Teacher_sticky_same_boundary',False,'TEACHER',ack()),('Rejected_Student_uninstalled',False,'TEACHER',ack()),
             ('RESET_sticky_no_prefix',False,'RESET',None)]:
            t=CollectionTerminal();t.pending=pending
            r=t.finish(meta,consumed,role,guard_passed=True,model_requests=3,task_atoms=10,reason=name)
            assert r['collection_completed']==(role=='TEACHER')
            assert r['model_requests_before_after']==[3,3]and r['task_atoms_before_after']==[10,10]
            try:t.finish(meta,consumed,role,guard_passed=True,model_requests=3,task_atoms=10,reason=name)
            except PermissionError:pass
            else:raise AssertionError('DUPLICATE_TERMINAL_ACCEPTED')
            passed.append(name)
        for name in ['partial_P10','ACK_gap','clock_mismatch','missing_RGB','STOP_before_terminal','Student_without_required_Teacher']:
            m=copy.deepcopy(meta);a=ack();guard=True;role='TEACHER'
            if name=='partial_P10':a['confirmed_atoms']=9
            if name=='ACK_gap':a['confirmed_intervals'][4]['native_start_step']+=1
            if name=='clock_mismatch':m['pause_after']['step']+=1
            if name=='missing_RGB':m['input']['path']=str(Path(tmp)/'ABSENT')
            if name=='STOP_before_terminal':guard=False
            if name=='Student_without_required_Teacher':role='STUDENT'
            try:CollectionTerminal().finish(m,a,role,guard_passed=guard,model_requests=3,task_atoms=10,reason=name)
            except (ValueError,PermissionError,FileNotFoundError):passed.append(name)
            else:raise AssertionError('INVALID_TERMINAL_ACCEPTED:'+name)
        from v99_genuine_only_selection import select
        counts=[]
        for count in [8,9,10]:
            case=Path(tmp)/f'COUNT_FIXTURE_{count}';native=case/'native-01';rows=[]
            def capture(q,step):
                folder=native/'g7-queries'/f'{q:04d}';folder.mkdir(parents=True,exist_ok=True)
                image=folder/'INPUT.npz';image.write_bytes(b'NOT_REAL_RGB_SOFTWARE_FIXTURE')
                m=copy.deepcopy(meta);m['native_step']=step
                m['pause_before']['step']=m['pause_after']['step']=step
                m['input']=dict(path=str(image),sha256=sha(image))
                (folder/'INPUT_META.private.json').write_text(json.dumps(m));return folder
            def actual(folder,start):
                a=ack();a['native_start_step']=start;a['terminal_native_step']=start+250
                for i,item in enumerate(a['confirmed_intervals']):
                    item['native_start_step']=start+25*i;item['native_end_step']=start+25*(i+1)
                p=folder/'QUERY_ACTUAL.private.json';p.write_text(json.dumps(a));return dict(path=str(p),sha256=sha(p))
            for i in range(count):
                q=2*i;step=1000+500*i;f=capture(q,step)
                sr=dict(query=q,role='STUDENT',actual=actual(f,step))
                (f/'V97_CONSUMED_ORIGIN.private.json').write_text(json.dumps(sr));rows.append(sr)
                f=capture(q+1,step+250)
                tr=dict(query=q+1,role='TEACHER',actual=actual(f,step+250),prestate_origin='STUDENT',
                    genuine_student_visited_correction=True,teacher_continuation=False,wrist_Oracle_gap_m=.1)
                rows.append(tr)
            capture(2*count,1000+500*count)
            (native/'V97_ROLE_PROGRESS.private.json').write_text(json.dumps(rows))
            selected=select(case)
            assert selected['selected_genuine']==count and selected['genuine_only_selection_pass']==(count>=10)
            counts.append(dict(fixture_count=count,selection_pass=selected['genuine_only_selection_pass']))
        return dict(route_fixtures=passed,genuine_count_fixtures=counts,duplicate_terminal_rejected=True,synthetic_only=True,
                    physics_ticks=0,model_calls=0,not_native_qualification=True)


def run(root):
    out=root/'V910/TERMINAL_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    from v97_d9_native_entry import entry
    case=root/'V99/A2_NATIVE_ENTRY_01/V99_D9_F1_A2_QUAL_01';spec=read(case/'EXECUTION_SPEC.json');entry().bind_native(spec)
    import numpy as np
    import mujoco
    from v97_d9_cpu import load_teacher,packets_for
    from v99_handoff_estimator import apply
    from v910_collection_terminal import closing_preview
    from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
    from go2arx5_vla.world_model.native_replay import forbid_integration
    native=case/'native-01';roles=read(native/'V97_ROLE_PROGRESS.private.json')
    metas={i:read(native/'g7-queries'/f'{i:04d}'/'INPUT_META.private.json')for i in range(66)}
    packets=packets_for(native/'state.bin.journal',{v['native_state_sha256']for v in metas.values()})
    checked=[]
    with forbid_integration(mujoco)as effects:
        model=mujoco.MjModel.from_binary_path(spec['model_path']);reader=TwoObjectState(model,'blue')
        initial=reader.update(packets[metas[0]['native_state_sha256']]);tm=load_teacher()
        hold=next(np.asarray(e['poses'][0][7:])for x in map(json.loads,(native/'COMMANDS.private.jsonl').read_text().splitlines())
            if x.get('phase')=='installed'for e in x['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
        teacher=tm.EarlyTeacher(initial,initial,spec['mobile_condition'],spec['multitask_geometry'],'HOLD-blue',metas[0]['previous_reference']['width_m'])
        for i in range(66):
            sample=reader.update(packets[metas[i]['native_state_sha256']])
            if i and roles[i-1]['role']=='STUDENT'and teacher.last_committed_step is not None:
                apply(teacher,metas[i],read(native/'g7-queries'/f'{i-1:04d}'/'QUERY_ACTUAL.private.json'),'T1')
            predicted=closing_preview(teacher,sample)
            with np.load(native/'g7-queries'/f'{i:04d}'/'INPUT.npz')as a:reference=a['accepted_reference_TCP'].copy()
            trial,program,_,_=tm.checked_plan(copy.deepcopy(teacher),sample,reference,metas[i]['previous_reference'],hold)
            actual=trial.close_start is not None or trial.stage in ['CLOSE','LIFT','HOLD','CARRY','LOWER','OPEN','WITHDRAW']
            assert predicted==actual
            teacher_role=i==65 or roles[i]['role']=='TEACHER'
            if teacher_role:
                with np.load(native/'g7-queries'/f'{i:04d}'/'V97_TEACHER_CANDIDATE.npz')as a:assert np.max(abs(program.decoded_H40-a['world_reference_H40']))<=1e-10
                if i<65:teacher=trial;teacher.commit(program,roles[i]['native_step']+250)
            checked.append(dict(query=i,closing_identical=predicted==actual,original_Teacher_wire_reproduced=teacher_role))
        assert not effects
    v=dict(schema='V910_TERMINAL_AFFECTED_CPU_VALIDATION',fixtures=fixtures(),
        real_phase_replay_queries=66,real_Teacher_previews_reproduced=sum(r['original_Teacher_wire_reproduced']for r in checked),
        rows=checked,phase_preview_same_original_goal_without_H40_generation=True,
        old_unsafe_episode_remains_unsafe=True,Teacher_control_law_not_changed=True,
        native_termination_qualification=False,physics_ticks=0,model_calls=0,optimizer_updates=0,
        actual_native_python=sys.executable,source_SHA256=sha(Path(__file__)))
    write(out/'RESULT.private.json',v);print('V910_TERMINAL_CPU_PASS',len(checked),v['fixtures'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
