"""Prespecified TRAIN archive-only Teacher candidate cost pilot, never labels."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def ref(p):return dict(path=str(p),sha256=sha(p))


def prepare(root):
    out=root/'V910/ANCHOR_PILOT_01';assert not out.exists()
    source=root/'V99/CPU_REPLAY_01/REPLAY_REGISTRY.private.json'
    old=read(source);rows=[];excluded=[]
    risk={(r['episode'],r['query']):r for r in map(json.loads,
        (root/'V97/R0_CPU_01/RISK_QUERY_DIAGNOSTICS.private.jsonl').read_text().splitlines())}
    protected=set()
    for c in read(root/'V96/ROSTER.json')['cards']:
        if c['critic_role']=='HELDOUT':protected.add(c['source_scene']['sha256'])
    protected.add(read(root/'V97/D9_ROSTER.json')['cards'][2]['scene_SHA256'])
    for ep in old:
        if ep['kind']!='STUDENT':continue
        case=Path(ep['case']);spec=read(pinned(ep['spec']));result=read(pinned(ep['result']))
        layout=spec['mobile_condition']['layout']
        if spec.get('collection_split')!='TRAIN' or '-G00' in layout or '-G01' in layout or ep['scene']in protected:
            excluded.append(dict(episode=ep['id'],layout=layout,reason='PROTECTED_OR_NON_TRAIN_OR_G00_G01'));continue
        assert result['shutdown_clean']
        for order,q in enumerate(ep['queries']):
            meta=read(case/'native-01/g7-queries'/f'{q:04d}'/'INPUT_META.private.json')
            current=risk[(ep['id'],q)]
            rows.append(dict(case=str(case),episode=ep['id'],query=q,input=meta['input'],
                native_spec=ep['spec'],source_split='TRAIN',bucket='OFFLINE_TEACHER_CANDIDATE',
                layout=layout,current_gap_m=current['true_current_distance_m'],
                progress_quartile=order,phase_proxy='PRELOCKED_OBSERVED_PROGRESS_QUARTILE_NOT_TEACHER_PHASE',
                prior_replay_known=True,actual_episode_unsafe=result['unsafe']))
    # Unsafe A2 is explicitly quarantined and never joins safe training outputs.
    case=root/'V99/A2_NATIVE_ENTRY_01/V99_D9_F1_A2_QUAL_01';n=case/'native-01'
    genuine=[r for r in read(n/'V97_ROLE_PROGRESS.private.json')if r['genuine_student_visited_correction']]
    chosen=np.rint(np.linspace(0,len(genuine)-1,16)).astype(int)
    assert len(set(chosen.tolist()))==16
    for i in chosen:
        row=genuine[int(i)];q=row['query'];meta=read(n/'g7-queries'/f'{q:04d}'/'INPUT_META.private.json')
        rows.append(dict(case=str(case),episode=case.name,query=q,input=meta['input'],
            native_spec=ref(case/'EXECUTION_SPEC.json'),source_split='TRAIN_DIAGNOSTIC_ONLY',
            bucket='UNSAFE_EPISODE_DIAGNOSTIC',layout='CHV1-TRAIN-F1-G03',
            current_gap_m=row['wrist_Oracle_gap_m'],observed_teacher_phase=row['Teacher_stage'],
            progress_quartile=min(3,int(4*i/len(genuine))),prior_replay_known=False,actual_episode_unsafe=True))
    # Explicit state/RGB duplicate exclusion, separately for protected old78.
    actors=read(root/'F6/PACKETS_02/ACTORS.json')['rows'];contexts=read(root/'F6/PACKETS_02/CONTEXT.private.json')['rows']
    held={k:set()for k in ('state_eef10','body_rgb','wrist_rgb')}
    for a,c in zip(actors,contexts,strict=True):
        if c['head_train']:continue
        p=root/'F6/PACKETS_02'/a['file'];assert sha(p)==a['SHA256']
        with np.load(p)as f:
            for k in held:held[k].add(hashlib.sha256(f[k].tobytes()).hexdigest())
    selected=[];seen=set()
    for row in rows:
        p=pinned(row['input'])
        with np.load(p)as f:finger={k:hashlib.sha256(f[k].tobytes()).hexdigest()for k in held}
        key=tuple(finger.values())
        if key in seen or any(finger[k]in held[k]for k in held):
            excluded.append(dict(episode=row['episode'],query=row['query'],reason='DUPLICATE_OR_PROTECTED78'));continue
        seen.add(key);selected.append(row)
    assert 0<len(selected)<=64
    out.mkdir(mode=0o700)
    write(out/'ROSTER.private.json',dict(schema='V910_OFFLINE_TEACHER_ANCHORS_PRELOCKED',
        epoch=time.time(),source=ref(source),source_code=ref(Path(__file__)),rows=selected,excluded=excluded,
        rule='Existing four temporal-quantile anchors per eligible prior TRAIN episode; unsafe A2 sixteen uniform genuine boundaries; deduplicate before any new candidate',
        exclude_G00_G01_critic_and_protected78=True,candidate_generated=0,physics_ticks=0,
        old_replay_anchors_previously_examined_not_blind_confirmatory=True,
        no_F9_RECAP_or_Actor_label_authority=True))
    print('V910_ANCHOR_ROSTER_LOCKED',len(selected),dict(Counter(r['bucket']for r in selected)),flush=True)


def run(root):
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
    from v97_d9_cpu import load_teacher,packets_for
    from v97_d9_boundary import complete_boundary
    from v99_handoff_estimator import apply
    original=root/'V910/ANCHOR_PILOT_01';roster_path=original/'ROSTER.private.json';roster=read(roster_path)
    extended=os.environ.get('V910_ANCHOR_FULL_CHECKS')=='1'
    out=root/'V910/ANCHOR_PILOT_02'if extended else original
    if extended:out.mkdir(mode=0o700)
    assert not(out/'ACTUAL.json').exists()
    prior={(r['episode'],r['query']):r for r in read(original/'ACTUAL.json')['rows']}if extended else{}
    tm=load_teacher();results=[];started=time.monotonic()
    with forbid_integration(mujoco)as effects:
        for case_name in dict.fromkeys(r['case']for r in roster['rows']):
            case=Path(case_name);native=case/'native-01'
            subset=[r for r in roster['rows']if r['case']==case_name]
            spec=read(pinned(subset[0]['native_spec']));model=mujoco.MjModel.from_binary_path(spec['model_path'])
            reader=TwoObjectState(model,'blue')
            metas={q:read(native/'g7-queries'/f'{q:04d}'/'INPUT_META.private.json')for q in [0]+[r['query']for r in subset]}
            packets=packets_for(native/'state.bin.journal',{m['native_state_sha256']for m in metas.values()})
            initial=reader.update(packets[metas[0]['native_state_sha256']])
            hold=next(np.asarray(e['poses'][0][7:])for c in map(json.loads,(native/'COMMANDS.private.jsonl').read_text().splitlines())
                if c.get('phase')=='installed'for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
            for row in subset:
                q=row['query'];meta=metas[q];now=time.perf_counter();detail={}
                try:
                    consumed=read(native/'g7-queries'/f'{q-1:04d}'/'QUERY_ACTUAL.private.json')
                    complete_boundary(meta,consumed)
                    sample=reader.update(packets[meta['native_state_sha256']]);assert sample['safety_valid']and not sample['native_abort']
                    with np.load(pinned(row['input']))as f:reference=f['accepted_reference_TCP'].copy()
                    teacher=tm.EarlyTeacher(initial,sample,spec['mobile_condition'],spec['multitask_geometry'],
                        spec.get('task_instruction_id','HOLD-blue'),meta['previous_reference']['width_m'])
                    sync=apply(teacher,meta,consumed,'T1')
                    teacher,program,evidence,margin=tm.checked_plan(teacher,sample,reference,meta['previous_reference'],hold)
                    detail=dict(original_Teacher_H40_G7_and_program_pass=True,estimated_phase=teacher.stage,
                        T1_hidden_state_explicitly_estimated=True,velocity_not_clipped=True,
                        nominal_unexecuted_H40_SHA256=hashlib.sha256(program.decoded_H40.tobytes()).hexdigest(),original_margin=margin)
                    if extended:
                        from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
                        from go2arx5_vla.world_model.multitask_contact_v6 import preview_permitted
                        from go2arx5_vla.trajectory.so3 import quat_to_matrix
                        from scripts.pi0294.task_path_model import certify_chunk
                        from scripts.pi0294.task_gripper_contract import require_working_target
                        from scripts.pi0292.eval_contract import matrix10
                        from types import SimpleNamespace
                        assert detail['nominal_unexecuted_H40_SHA256']==prior[row['episode'],q]['nominal_unexecuted_H40_SHA256']
                        program.validate_envelope();wires=[]
                        for cursor in [0,7]:
                            view=SimpleNamespace(spec={'mobile_stage':'L1'},mobile_program=program,mobile_program_start_step=sample['native_step'],observe=lambda:dict(step=sample['native_step']+25*cursor))
                            action=program.preview(cursor);transport.validate_preview(view,action,sample['tcp']);require_working_target(action[:,9])
                            doc=transport.document(action,mode='M_FREE',base_poses=None)
                            assert len(doc['ee']['waypoints'])==41 and 'base'not in doc
                            wires.append(hashlib.sha256(json.dumps(doc,separators=(',',':')).encode()).hexdigest())
                        history=[]
                        for interval in consumed['confirmed_intervals'][-2:]:
                            pose=interval['accepted_boundary']['accepted_pose7'];T=np.eye(4);T[:3,3]=pose[:3];T[:3,:3]=quat_to_matrix(pose[3:])
                            history.append(dict(pose=T,end_native_step=interval['native_end_step']))
                        try:
                            shadow=certify_chunk(model,sample,matrix10(program.preview(0)),
                                stage='approach'if teacher.stage in ['PREGRASP','DESCEND']else teacher.stage.lower(),history=history,
                                contact_rule=lambda names,distance,phase:preview_permitted(names[0],names[1],distance,phase,'blue'))
                            detail['static_fixed_root_shadow_pass']=True
                        except ValueError as error:
                            detail['static_fixed_root_shadow_pass']=False;detail['static_fixed_root_shadow_rejection']=str(error)
                        detail.update(original_world_41point_wire_CPU_pass=True,wire_SHA256=wires,
                            same_candidate_bytes_as_first_pass=True,shadow_not_original_M_FREE_hard_gate=True)
                except (ValueError,RuntimeError,KeyError)as error:
                    detail=dict(original_Teacher_H40_G7_and_program_pass=False,rejection_type=type(error).__name__,rejection=str(error))
                results.append(dict(episode=row['episode'],query=q,bucket=row['bucket'],current_gap_m=row['current_gap_m'],
                    CPU_wall_seconds=time.perf_counter()-now,**detail,candidate_executed=False,
                    original_L1_Student_neural_compiler_run=False,real_WBC_state_recovered=False,
                    F9_label_admitted=False,RECAP_transition_admitted=False))
        assert not effects
    actual=dict(schema='V910_UNEXECUTED_TEACHER_ANCHOR_PILOT_ACTUAL',roster=ref(roster_path),
        source=ref(Path(__file__)),anchors=len(results),rows=results,
        original_Teacher_candidate_pass=sum(r['original_Teacher_H40_G7_and_program_pass']for r in results),
        buckets=dict(Counter(r['bucket']for r in results)),total_wall_seconds=time.monotonic()-started,
        candidate_CPU_wall_seconds=sum(r['CPU_wall_seconds']for r in results),
        phase_hidden_state_not_historical_Teacher_truth=True,only_past_and_current_real_state_used=True,
        extended_original_native_wire_and_static_shadow=extended,
        Student_neural_L1_not_used_for_Teacher_world_reference_program=True,
        actual_native_WBC_selected_policy_and_dynamics_never_recovered=True,
        new_model_calls=0,physics_ticks=0,optimizer_updates=0,executed_labels=0)
    write(out/'ACTUAL.json',actual)
    print('V910_OFFLINE_CANDIDATES',len(results),actual['original_Teacher_candidate_pass'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);a=p.parse_args();(prepare if a.mode=='prepare'else run)(a.root)
