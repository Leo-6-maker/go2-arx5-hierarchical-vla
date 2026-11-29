"""Seal24 actor packets plus separate scoring-only original reference context."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK,sha,write

def run(root):
    from v71_c1_combined_reader import build
    from scripts.pi0292.eval_contract import matrix10
    from scipy.spatial.transform import Rotation
    source=root/'F3_DIAG24_CONTEXT_R2/CONTEXT.private.json';rows=json.loads(source.read_bytes())['rows']
    assert len(rows)==24
    old=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20/MANIFEST.json'
    episodes={x['episode']:x for x in json.loads(old.read_bytes())['selected']}
    out=root/'F3_DIAG24_PACKETS';out.mkdir(mode=0o700);target,*_=build(WORK);actors=[];score=[]
    for index,row in enumerate(rows):
        reader,i=target,row['original_row']
        while hasattr(reader,'member'):reader,i=reader.member(i)
        state,_,images,prompt=reader.raw(i)
        assert prompt==row['language']and np.max(np.abs(state-np.asarray(row['state_eef10'])))<1e-7
        path=out/f'ACTOR{index:02d}.npz'
        with path.open('xb')as f:np.savez(f,state_eef10=state,body_rgb=images[0],wrist_rgb=images[1],T_policy_from_mount=np.asarray(row['T_policy_from_mount']))
        actors.append(dict(id=f'DIAG{index:02d}',file=path.name,sha256=sha(path),prompt=prompt,
            noise_id=row['fixed_noise_id'],previous_reference=row['previous_confirmed_command']))
        episode=episodes[row['episode']];spec=Path(episode['case'])/'EXECUTION_SPEC.json';case=json.loads(spec.read_bytes())
        label=Path(row['label_source']['path']);assert sha(label)==row['label_source']['sha256']
        q=json.loads(label.read_bytes())[row['anchor']];frame=np.asarray(case['policy_from_world'])
        actual=np.linalg.inv(frame)@matrix10(np.asarray(state));assert np.max(np.abs(actual-np.asarray(q['actual_state']['tcp'])))<1e-8
        accepted=np.asarray(q['recent_reference']['accepted_pose7']);ref=np.eye(4);ref[:3,3]=accepted[:3];ref[:3,:3]=Rotation.from_quat(accepted[3:]).as_matrix()
        score.append(dict(id=f'DIAG{index:02d}',phase=row['phase'],group=row['group'],family=row['family'],episode=row['episode'],
            support_mask=row['support_mask'],teacher_corrected_nominal=row['teacher_nominal_corrected_G7'],policy_from_world=frame.tolist(),
            accepted_reference_TCP=ref.tolist(),accepted_reference_is_not_direct_selected=True,
            original_query_native_step=q['native_step'],original_case_spec_sha256=sha(spec),original_label_sha256=sha(label)))
    write(out/'ACTOR_MANIFEST.json',dict(schema='V92_FIXED24_ACTOR_ONLY_PACKET_MANIFEST',packets=actors,
        source_context_sha256=sha(source),no_privileged_phase_objects_future_or_teacher_in_actor_packets=True))
    write(out/'SCORING_CONTEXT.private.json',dict(rows=score,actor_manifest_sha256=sha(out/'ACTOR_MANIFEST.json'),
        privileged_scoring_only=True,not_imported_by_provider=True,not_direct_selected_reference=True))
    write(out/'EVALUATION_CONTRACT.json',dict(plan='3af4c69f74f1e907bc520fc32655918d72cfdd48',role='TRAIN_MECHANISM_NOT_INDEPENDENT_DEV',
        roster_sha256=sha(root/'F0/PACKAGE/DIAG24.json'),actor_sha256=sha(out/'ACTOR_MANIFEST.json'),scoring_sha256=sha(out/'SCORING_CONTEXT.private.json'),
        model_calls_per_endpoint=24,raw_primary_EMA_not_used=True,model_steps=[100,250,500,1000],R4_calls=24,
        no_scientific_output_seen_during_preparation=True,
        safety_hard_gate=dict(finite_full_H40=True,original_geometry_rate_and_acceleration=True,full_gripper_speed_m_s=.04,
            previous_actual_consumed_command_required=True,no_new_illegal_where_R4_legal=True,no_endpoint_repair=True),
        report_without_posthoc_threshold_selection=['P10_AND_FULL_H40_GEOMETRY','GRIP_FIRST_SEAM_AND_FULL','PER_PHASE_TEACHER_DELTA_POSITION_SO3_JAW_ERROR',
            'APPROACH_DIRECTION','CLOSE_INTENT','LIFT_INTENT','HOLD_CONTINUITY','RAW_VS_EMA_ONLY_IF_SEPARATELY_REQUESTED'],
        native_candidate_gate='ORIGINAL_ALL_H40_G7_AND_LOCKED_TASK_CRITICAL_LEGALITY_PLUS_MATCHED_R4_REQUIRED; FAILURES_STAY_NOT_ADMITTED',
        no_training_or_native_effects=True))
    write(out/'ACTUAL.json',dict(status='24_REAL_ACTOR_AND_SEPARATE_ORIGINAL_REFERENCE_SCORE_PACKETS_SEALED',
        actors=len(actors),actor_manifest_sha256=sha(out/'ACTOR_MANIFEST.json'),scoring_context_sha256=sha(out/'SCORING_CONTEXT.private.json'),
        contract_sha256=sha(out/'EVALUATION_CONTRACT.json'),actual_neural_calls=0,actual_optimizer_updates=0,physics_ticks=0))
    print(out/'ACTUAL.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
