"""Real native-interpreter Teacher/H40/G7/L1 replay. No World, renderer or policy."""
import argparse
from collections import Counter
import copy
import hashlib
import inspect
import json
from pathlib import Path
import os
import resource
import sys
import time
from types import SimpleNamespace


def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
    with Path(p).open('x')as f:json.dump(v,f,indent=2);f.write('\n')


def run(root):
    begin=time.monotonic();stage=root/'V99/CPU_REPLAY_01';contract=read(stage/'PRESPEC.json')
    out=stage/'ATTEMPT_03';assert not out.exists();out.mkdir(mode=0o700)
    prior_result=stage/'ATTEMPT_02/TEACHER_HANDOFF_FEASIBILITY_ACTUAL.json'
    cached={(r['id'],r['query'],r['method']):r for r in read(prior_result)['rows']}
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[-2:]));resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
    registry=read(stage/'REPLAY_REGISTRY.private.json')
    assert sha(stage/'REPLAY_REGISTRY.private.json')==contract['registry']['sha256']
    representative=read(root/'V98/D9_ENTRY_01/V97_D9_F1_CLOCK_SUCCESSOR_01/EXECUTION_SPEC.json')
    assert Path(sys.executable).resolve()==Path(representative['python']).resolve()
    source=Path(representative['source_root'])
    sys.path[:0]=[str(source/'src'),str(source)]
    import numpy as np
    import mujoco
    from v97_d9_cpu import load_teacher,packets_for
    from v99_handoff_estimator import apply,Infeasible,state
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
    from go2arx5_vla.world_model.multitask_teacher_v6 import MultitaskTeacher
    from go2arx5_vla.world_model.multitask_contact_v6 import preview_permitted
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
    from go2arx5_vla.world_model.fusion_trajectory_adapter import _geometry
    from go2arx5_vla.sla_adapter.dense_g7_v6 import label_margin_report
    from go2arx5_vla.world_model.mobile_continuous_teacher_v2 import rotation_vector
    from scripts.pi0294.base_intent import eef_document
    from scripts.pi0294.task_gripper_contract import require_working_target
    from scripts.pi0294.task_path_model import certify_chunk
    from scripts.pi0292.eval_contract import matrix10
    # The actual physical entry's source is loaded for identity, never invoked.
    from v97_d9_native_entry import entry
    native_entry=entry();assert callable(native_entry.case_main)
    tm=load_teacher();module_identities={}
    for fn in [transport.validate_preview,transport.document,certify_chunk,MultitaskTeacher,tm.checked_plan,tm.EarlyTeacher]:
        p=Path(inspect.getfile(fn));module_identities[str(p)]=sha(p)
    # Reject an older import tree instead of passing a different code path.
    for p in [Path(inspect.getfile(transport.validate_preview)),Path(inspect.getfile(certify_chunk)),Path(inspect.getfile(MultitaskTeacher))]:
        assert p.is_relative_to(source),(p,source)
        rel=str(p.relative_to(source));expected=representative['source_files'][rel]
        expected=expected['sha256']if isinstance(expected,dict)else expected
        assert sha(p)==expected,rel
    write(out/'CPU_RUN_START_ACTUAL.json',dict(epoch=time.time(),native_python=sys.executable,
        source=ref(Path(__file__)),estimator=ref(Path(__file__).parent/'v99_handoff_estimator.py'),
        native_entry=ref(Path(native_entry.__file__)),module_identities=module_identities,
        CPU_affinity=sorted(os.sched_getaffinity(0)),new_World=False,model_calls=0))

    def base(case):
        for line in(case/'native-01/COMMANDS.private.jsonl').open():
            c=json.loads(line)
            for e in c.get('evidence',[])if c.get('phase')=='installed'else[]:
                if e.get('kind')=='installed'and len(e['poses'][0])==14:return np.asarray(e['poses'][0][7:])
        raise ValueError('ARCHIVED_INITIAL_BASE_HOLD_MISSING')

    def matrix(p):
        from go2arx5_vla.trajectory.so3 import quat_to_matrix
        T=np.eye(4);T[:3,3]=p[:3];T[:3,:3]=quat_to_matrix(p[3:]);return T

    def compile_program(program,sample,reference,previous,consumed,stage,model,cached_row):
        program.validate_envelope();margin=label_margin_report(program.decoded_H40,previous)
        if margin['training_margin_exceeded']or margin['original_execution_speed_exceeded']:raise ValueError('ORIGINAL_G7_COMPLETE_H40_REJECT')
        docs=[]
        for cursor in [0,7]:
            view=SimpleNamespace(spec={'mobile_stage':'L1'},mobile_program=program,mobile_program_start_step=sample['native_step'],
                observe=lambda:dict(step=sample['native_step']+25*cursor))
            action=program.preview(cursor);transport.validate_preview(view,action,sample['tcp']);require_working_target(action[:,9])
            doc=transport.document(action,mode='M_FREE',base_poses=None)
            assert 'base'not in doc and len(doc['ee']['waypoints'])==41
            assert doc==eef_document(action)
            wire=json.dumps(doc,separators=(',',':'));docs.append(dict(cursor=cursor,wire_sha256=hashlib.sha256(wire.encode()).hexdigest()))
        assert np.max(abs(matrix10(program.preview(0)[0])-reference))<1e-10
        history=[dict(pose=matrix(a['accepted_boundary']['accepted_pose7']),end_native_step=a['native_end_step'])for a in consumed['confirmed_intervals'][-2:]]
        assert cached_row['status']=='COMPILE_PASS'and docs==cached_row['checks']['native_41point_documents']
        shadow=cached_row['checks']['static_fixed_root_shadow']
        return dict(H40_original_envelope_pass=True,G7_original_pass=True,G7_margin=margin,L1_preview_and_world_wire_pass=True,
            native_41point_documents=docs,static_fixed_root_shadow=shadow,
            shadow_is_not_native_hard_gate_as_in_original_M_FREE=True,exact_wire_shadow_reused_from=ref(prior_result),
            live_guard_and_receiver_ACK='NOT_RUN_NO_ACTIVE_WORLD_OR_AUTHORITY',all_physical_protections_not_qualified_by_CPU=True)

    rows=[];baseline_replays=[]
    with forbid_integration(mujoco)as effects:
        for episode in registry:
            case=Path(episode['case']);spec=read(case/'EXECUTION_SPEC.json');native=case/'native-01'
            assert sha(case/'EXECUTION_SPEC.json')==episode['spec']['sha256']and sha(case/'RESULT.private.json')==episode['result']['sha256']
            assert spec['collection_split']=='TRAIN'
            model=mujoco.MjModel.from_binary_path(spec['model_path']);hold=base(case);samples_to_run=[]
            if episode['kind']=='TEACHER_CONTINUOUS':
                queries=read(native/'LIVE_DATA/QUERIES.private.json')
                for q in queries:
                    sample=q['actual_state']
                    for key in ['tcp','base_pose','object_pose','qpos','qvel','ctrl','finger_q','object_linear_velocity','object_angular_velocity']:
                        if key in sample:sample[key]=np.asarray(sample[key])
                    for obj in sample.get('objects',{}).values():
                        for key in ['pose','linear_velocity','angular_velocity']:
                            if key in obj:obj[key]=np.asarray(obj[key])
                initial=queries[0]['actual_state']
                teacher=MultitaskTeacher(initial,spec['mobile_condition'],spec['multitask_geometry'],spec['task_instruction_id'])
                prior=None;worst=0.
                for q in queries:
                    if q['query']>max(episode['queries']):break
                    sample=q['actual_state'];reference=matrix10(np.asarray(q['installed_reference_H40'])[0]);before=copy.deepcopy(teacher)
                    teacher,program,evidence,margin=tm.checked_plan(teacher,sample,reference,q['previous_confirmed_command'],hold)
                    error=float(np.max(abs(program.decoded_H40-np.asarray(q['nominal_world_H40']))));worst=max(worst,error)
                    assert error<=1e-10,(episode['id'],q['query'],error)
                    if q['query']in episode['queries']:
                        assert prior is not None
                        samples_to_run.append((q['query'],sample,reference,q['previous_confirmed_command'],prior,before,None))
                    assert q['actual_elapsed_prefix_ticks']==250 and q['partial_interval_ticks']==0 and len(q['intervals'])==10
                    teacher.commit(program,q['native_step']+250)
                    prior=dict(full_P10=True,confirmed_atoms=10,full_H40_compiled=True,native_start_step=q['native_step'],terminal_native_step=q['native_step']+250,
                        confirmed_intervals=[dict(native_start_step=a['start_native_step'],native_end_step=a['end_native_step'],accepted_boundary=a['boundary'])for a in q['intervals']])
                baseline_replays.append(dict(id=episode['id'],full_Teacher_H40_max_abs_error=worst,selected_boundaries=len(samples_to_run)))
            else:
                ids=sorted(set([0,1]+episode['queries']))
                paths={q:native/'g7-queries'/f'{q:04d}'for q in ids}
                metas={q:read(p/'INPUT_META.private.json')for q,p in paths.items()}
                packets=packets_for(native/'state.bin.journal',{m['native_state_sha256']for m in metas.values()})
                reader=TwoObjectState(model,'blue');samples={q:reader.update(packets[m['native_state_sha256']])for q,m in metas.items()}
                initial=samples[0]
                prior_teacher=None
                if episode['kind']=='ACTUAL_FAILED_HANDOFF':
                    m=metas[1]
                    with np.load(paths[1]/'INPUT.npz')as z:reference=z['accepted_reference_TCP'].copy()
                    prior_teacher=tm.EarlyTeacher(initial,samples[1],spec['mobile_condition'],spec['multitask_geometry'],spec['task_instruction_id'],m['previous_reference']['width_m'])
                    prior_teacher,program,_,_=tm.checked_plan(prior_teacher,samples[1],reference,m['previous_reference'],hold)
                    with np.load(paths[1]/'V97_TEACHER_CANDIDATE.npz')as z:assert np.max(abs(program.decoded_H40-z['world_reference_H40']))<=1e-10
                    actual=read(paths[1]/'QUERY_ACTUAL.private.json');assert actual['full_P10']and actual['confirmed_atoms']==10
                    prior_teacher.commit(program,actual['terminal_native_step'])
                for q in episode['queries']:
                    sample=samples[q];meta=metas[q]
                    with np.load(paths[q]/'INPUT.npz')as z:reference=z['accepted_reference_TCP'].copy()
                    consumed=read(paths[q].parent/f'{q-1:04d}'/'QUERY_ACTUAL.private.json')
                    teacher=copy.deepcopy(prior_teacher)if prior_teacher is not None else tm.EarlyTeacher(initial,sample,spec['mobile_condition'],spec['multitask_geometry'],spec['task_instruction_id'],meta['previous_reference']['width_m'])
                    samples_to_run.append((q,sample,reference,meta['previous_reference'],consumed,teacher,meta))
            for q,sample,reference,previous,consumed,teacher,meta in samples_to_run:
                v,w=state(consumed)
                common=dict(id=episode['id'],query=q,kind=episode['kind'],split=episode['split'],family=episode['family'],scene=episode['scene'],
                    native_step=sample['native_step'],actual_reference_velocity_m_s=v[-1].tolist(),actual_reference_acceleration_m_s2=((v[-1]-v[-2])/.05).tolist(),
                    actual_reference_angular_velocity_rad_s=w[-1].tolist(),actual_previous_jaw_reference_m=previous['width_m'],
                    original_H40_span_threshold_m=.015+1e-12,executed=False,correction_label=False)
                for method in ['T0','T1']:
                    trial=copy.deepcopy(teacher);row=dict(common,method=method)
                    try:
                        if episode['kind']=='TEACHER_CONTINUOUS':
                            estimate=dict(method='ORIGINAL_KNOWN_TEACHER_STATE_PRESERVED',estimated_inner_velocity=trial.inner_velocity.tolist(),
                                estimated_inner_angular_velocity=trial.inner_angular_velocity.tolist(),not_an_external_Student_handoff=True)
                        else:estimate=apply(trial,meta,consumed,method)
                        row['filter_state']=estimate
                        trial,program,evidence,margin=tm.checked_plan(trial,sample,reference,previous,hold)
                        raw=program.decoded_H40
                        reference_poses=matrix10(program.preview(0));outgoing_v=(reference_poses[1,:3,3]-reference_poses[0,:3,3])/.05
                        outgoing_w=rotation_vector(reference_poses[1,:3,:3]@reference_poses[0,:3,:3].T)/.05
                        row.update(status='COMPILE_PASS',Teacher_phase=trial.stage,H40_span_m=float(np.linalg.norm(raw[-1,:3]-raw[0,:3])),
                            H40_rotation_span_rad=float(np.linalg.norm(rotation_vector(matrix10(raw[-1])[:3,:3]@matrix10(raw[0])[:3,:3].T))),
                            raw_geometry=_geometry(program.desired_path,sample['tcp']),reference_geometry=_geometry(program.reference_path,reference),
                            actual_reference_seam=dict(incoming_segment_velocity_m_s=v[-1].tolist(),outgoing_segment_velocity_m_s=outgoing_v.tolist(),
                                translation_acceleration_m_s2=((outgoing_v-v[-1])/.05).tolist(),
                                angular_acceleration_rad_s2=((outgoing_w-w[-1])/.05).tolist(),
                                original_limit_comparison_pass=bool(np.linalg.norm((outgoing_v-v[-1])/.05)<=.25+1e-12 and np.linalg.norm((outgoing_w-w[-1])/.05)<=1.+1e-12),
                                added_readonly_diagnostic_not_threshold_change=True),
                            checks=compile_program(program,sample,reference,previous,consumed,trial.stage,model,cached[episode['id'],q,method]))
                    except Infeasible as e:row.update(status='INFEASIBLE_T1_STATE_CONSTRAINTS',reason=str(e),constraint_conflict=e.detail)
                    except (ValueError,RuntimeError)as e:
                        row.update(status='REJECTED_CANDIDATE_NOT_PROVEN_GLOBALLY_INFEASIBLE',reason=str(e),unreached_gates_not_passed=True)
                        tb=e.__traceback__
                        while tb:
                            raw=tb.tb_frame.f_locals.get('raw')if tb.tb_frame.f_code.co_name in ('decide','__init__')else None
                            if isinstance(raw,np.ndarray)and raw.shape==(40,10):
                                row.update(H40_span_m=float(np.linalg.norm(raw[-1,:3]-raw[0,:3])),
                                    forensic_G7_margin=label_margin_report(raw,previous))
                            tb=tb.tb_next
                    rows.append(row)
                    with(out/'ROWS_ACTUAL.jsonl').open('a')as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                    print('V99_REPLAY',episode['id'],q,method,row['status'],row.get('reason',''),flush=True)
                    assert time.monotonic()-begin<7200
    assert not effects
    assert 'scipy'not in sys.modules and not({'jax','torch','tensorflow'}&set(sys.modules))
    results=[]
    for split in ['KNOWN_REGRESSION','DEVELOPMENT','AUDIT']:
        for kind in ['ACTUAL_FAILED_HANDOFF','STUDENT','TEACHER_CONTINUOUS']:
            for method in ['T0','T1']:
                group=[r for r in rows if r['split']==split and r['kind']==kind and r['method']==method]
                if group:results.append(dict(split=split,kind=kind,method=method,n=len(group),compile_pass=sum(r['status']=='COMPILE_PASS'for r in group),
                    status_distribution=dict(Counter(r['status']for r in group)),failure_distribution=dict(Counter(r.get('reason','')for r in group if r['status']!='COMPILE_PASS'))))
    regress=[r for r in rows if r['kind']=='ACTUAL_FAILED_HANDOFF'and r['method']=='T1']
    audit=[r for r in rows if r['kind']=='STUDENT'and r['split']=='AUDIT'and r['method']=='T1']
    eligible=bool(len(regress)==2 and all(r['status']=='COMPILE_PASS'for r in regress+audit)and len(audit)>=8)
    value=dict(schema='V99_TEACHER_HANDOFF_FEASIBILITY_ACTUAL',contract=ref(stage/'PRESPEC.json'),registry=ref(stage/'REPLAY_REGISTRY.private.json'),
        actual_native_python=sys.executable,full_original_native_CPU_path=True,source=ref(Path(__file__)),estimator=ref(Path(__file__).parent/'v99_handoff_estimator.py'),
        exact_matched_wire_shadow_cache=ref(prior_result),added_actual_reference_seam_metrics=True,
        module_identities=module_identities,original_Teacher_exact_replay=baseline_replays,rows=rows,summary=results,
        prospective_native_proposal_CPU_conditions_pass=eligible,actual_native_science_allocated=False,
        no_velocity_truncation_or_hidden_Teacher_history_fabricated=True,live_physics_and_receiver_qualification='NOT_RUN',
        runtime_step_and_model_counter_zero=True,physics_ticks=0,model_calls=0,optimizer_updates=0,World_restore=False,
        static_Kinematic_shadow_not_actual_closed_loop=True,CPU_wall_seconds=time.monotonic()-begin,
        peak_RSS_kB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,CPU_affinity=sorted(os.sched_getaffinity(0)),
        new_training_or_fixed_component_or_native_experiment_budget_used=0,old_consumption_and_negative_results_unchanged=True)
    write(out/'TEACHER_HANDOFF_FEASIBILITY_ACTUAL.json',value)
    print('V99_REPLAY_COMPLETE',len(rows),eligible,json.dumps(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
