"""Bounded frozen-response validation on one existing D0 B0 rollout.

Prospective commands come from the first actually installed wire. Future ACKs
only verify label eligibility; future states are labels, never predictor input.
No fitting, network calls, render, FK, MjData, World, or physics.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write


def run(root):
    import json
    import mujoco
    from v98_wme_task_predict import pose7,pose_delta
    from v98_execution_replay import measure
    from v914_probe_math import forecast
    out=root/'V914/D0_RESPONSE_VALIDATION_01';out.mkdir()
    case=root/'V914/D0_03/V914_D0_00_B0';native=case/'native-01';spec=read(case/'EXECUTION_SPEC.json')
    model_pin=read(root/'V914/RESPONSE_01/RESPONSE_MODEL_ACTUAL.json')['models']
    assert sha(Path(model_pin['path']))==model_pin['sha256']
    write(out/'PRESPEC_BEFORE_RESULTS.json',dict(schema='V914_FROZEN_P0_P6_EXISTING_D0_VALIDATION',
        source=ref(Path(__file__)),models=model_pin,case_result=ref(case/'RESULT.private.json'),
        query_population='ALL_EXISTING_61_QUERIES_IN_ORDER_NO_OUTPUT_FILTERING',horizons_ms=[50,150,500],
        original_V98_full10_safe_ACK_and_preexecution_wire_mask=True,
        compare=['PERSISTENCE','IDEAL_REFERENCE','P0','P6'],refit_or_threshold_change=False,
        current_measured_fields_and_first_wire_only_in_X=True,
        future_ACK_only_admission_future_actual_TCP_only_labels=True,
        no_new_actor_or_training_or_native_qualification=True))
    with np.load(model_pin['path'],allow_pickle=False)as f:models={k:f[k].copy()for k in f.files}
    samples={}
    for line in(native/'MOBILE_SAMPLES.private.jsonl').open():
        s=json.loads(line)
        if s['ticks']==25 and s['safety_valid']and s['native_end_step']>=5703:samples[s['native_end_step']]=s
    boundaries={};installed={}
    for line in(native/'COMMANDS.private.jsonl').open():
        c=json.loads(line)
        if c.get('phase')=='mobile-accepted-boundary-050':boundaries[c['native_step']]=c
        if c.get('phase')=='installed':
            entries=[e for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==7]
            if entries:installed[c['wire_sha256']]=entries[0]
    metadata=mujoco.MjModel.from_binary_path(spec['model_path'])
    jaw_indices=[int(metadata.jnt_qposadr[metadata.joint(n).id])for n in ['task_left_slide','task_right_slide']]
    records=[];eligibility=[];missing=Counter();max_wire_error=0.;max_clock_error=0.
    from scipy.spatial.transform import Rotation
    folders=sorted((native/'g7-queries').iterdir());assert len(folders)==61
    for folder in folders:
        q=int(folder.name);a=read(folder/'QUERY_ACTUAL.private.json');m=read(folder/'INPUT_META.private.json');t=m['native_step']
        reason=None
        if not(a.get('full_P10')and a.get('full_H40_compiled')and a.get('confirmed_atoms')==10):reason='ORIGINAL_INCOMPLETE_P10'
        elif t not in samples or t-25 not in samples or t not in boundaries or t-25 not in boundaries:reason='ORIGINAL_MISSING_CURRENT_OR_PAST_SAFE_ATOM_AND_REFERENCE'
        elif a['native_start_step']!=t or a['terminal_native_step']!=t+250:reason='ORIGINAL_CLOCK_MISMATCH'
        if reason:
            missing[reason]+=1;eligibility.append(dict(query=q,native_tick=t,eligible=False,reason=reason));continue
        atoms=a['confirmed_intervals'];candidate=installed.get(atoms[0]['wire_sha256'])
        if candidate is None:reason='NO_PREEXECUTION_FIRST_WIRE'
        elif abs(candidate['observation_time_s']-t*.002)>1e-8 or abs(candidate['bound_start']-t*.002)>1e-8:reason='ORIGINAL_CANDIDATE_TIME_MISMATCH'
        elif len(candidate['poses'])<11:reason='ORIGINAL_SHORT_FIRST_WIRE'
        if reason:
            missing[reason]+=1;eligibility.append(dict(query=q,native_tick=t,eligible=False,reason=reason));continue
        errors=[float(np.max(np.abs(np.asarray(candidate['poses'][i+1])-np.asarray(x['accepted_boundary']['accepted_pose7']))))for i,x in enumerate(atoms)]
        max_wire_error=max(max_wire_error,max(errors))
        if any(x['native_start_step']!=t+25*i or x['native_end_step']!=t+25*(i+1)or not x['accepted_boundary']['exact_receiver_knot']or errors[i]>1e-7 for i,x in enumerate(atoms)):
            reason='ORIGINAL_FUTURE_ACK_NOT_MATCHING_FIRST_KNOWN_WIRE'
        elif any(t+k not in samples for k in range(25,251,25)):reason='ORIGINAL_MISSING_FUTURE_SAFE_ATOM'
        if reason:
            missing[reason]+=1;eligibility.append(dict(query=q,native_tick=t,eligible=False,reason=reason));continue
        eligibility.append(dict(query=q,native_tick=t,eligible=True))
        current=samples[t];T=np.asarray(current['actual_TCP']);width=float(np.mean(np.asarray(current['qpos'])[jaw_indices]));previous=float(m['previous_reference']['width_m'])
        state=measure(current);six=state[[3,4,5,0,1,2]]
        current_pose=np.r_[T[:3,3],Rotation.from_matrix(T[:3,:3]).as_rotvec()]
        for h in [50,150,500]:
            index=h//50;C=pose7(candidate['poses'][index]);future=samples[t+h//2]
            clock_error=abs(candidate['times'][index]-(t*.002+h/1000));assert clock_error<=1e-8
            max_clock_error=max(max_clock_error,clock_error)
            truth=np.asarray(future['actual_TCP'])[:3,3]-T[:3,3]
            x14=np.r_[current_pose,width,pose_delta(T,C),previous];assert x14.shape==(14,)
            predictions={}
            for arm in ['P0','P6']:
                p=forecast(models,arm,h,np.r_[x14,np.zeros(6)if arm=='P0'else six])
                delta=np.asarray(p['predicted_delta_TCP_world_m']);predictions[arm]=dict(**p,error_m=(delta-truth).tolist())
            records.append(dict(query=q,native_tick=t,horizon_ms=h,truth_delta_m=truth.tolist(),
                previous_consumed_jaw_m=previous,current_measured_jaw_m=width,first_wire_SHA256=atoms[0]['wire_sha256'],
                prospective_pose7=candidate['poses'][index],prospective_time_s=candidate['times'][index],
                persistence_error_m=(-truth).tolist(),ideal_reference_error_m=(C[:3,3]-T[:3,3]-truth).tolist(),models=predictions))
    summaries=[]
    for h in [50,150,500]:
        rows=[x for x in records if x['horizon_ms']==h]
        for arm in ['PERSISTENCE','IDEAL_REFERENCE','P0','P6']:
            errors=[x['persistence_error_m']if arm=='PERSISTENCE'else x['ideal_reference_error_m']if arm=='IDEAL_REFERENCE'else x['models'][arm]['error_m']for x in rows]
            e=np.asarray(errors);summary=dict(horizon_ms=h,model=arm,rows=len(rows),TCP_delta_RMSE_mm=float(1000*np.sqrt(np.mean(np.sum(e*e,axis=1)))))if rows else dict(horizon_ms=h,model=arm,rows=0,TCP_delta_RMSE_mm=None)
            if arm in ['P0','P6']:
                support=[x for x in rows if x['models'][arm]['in_support']]
                summary.update(in_support_rows=len(support),out_of_support_rows=len(rows)-len(support),
                    in_support_RMSE_mm=float(1000*np.sqrt(np.mean([np.sum(np.asarray(x['models'][arm]['error_m'])**2)for x in support])))if support else None)
            summaries.append(summary)
    write(out/'ROWS.private.json',records)
    write(out/'ACTUAL.json',dict(schema='V914_FROZEN_RESPONSE_NEW_ROLLOUT_VALIDATION',prespec=ref(out/'PRESPEC_BEFORE_RESULTS.json'),
        query_denominator=61,eligible_queries=sum(x['eligible']for x in eligibility),query_admission=eligibility,missing=dict(missing),
        predictive_rows=len(records),summaries=summaries,max_first_wire_ACK_pose_error=max_wire_error,max_first_wire_clock_error_s=max_clock_error,
        scene_SHA256=spec['frozen_files'][spec['model_path']],source_scene_seen_in_fit=bool(spec['frozen_files'][spec['model_path']]in set(models['G_SCENE_500'].tolist())),
        same_existing_B0_episode_all_queries_not_independent_trials=True,
        new_policy_or_trajectory_candidate_fitted=False,new_neural_calls=0,new_optimizer_updates=0,new_Worlds=0,new_physics_ticks=0,
        new_closed_form_fits=0,GT_future_labels_never_in_X=True,no_C6_or_C0_counterfactual_response_claimed=True,
        not_a_new_RELEASE_GATE_or_safety_qualification=True,model_pin=model_pin,metadata_only_model_no_MjData_FK_render_or_step=True))
    print('D0_FROZEN_RESPONSE_VALIDATION_COMPLETE',len(records),dict(missing),summaries,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root);assert not effects
