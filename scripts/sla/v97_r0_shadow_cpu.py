"""V97 CPU shadow: causal compiled P10 + geometric vision baseline, separate Oracle."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import mujoco
from scipy import ndimage
from scipy.spatial.transform import Rotation
from scripts.pi0292.eval_contract import matrix10
from scripts.sla.m38_native_link_v1 import compile_link
from go2arx5_vla.world_model.native_replay import forbid_integration
from v94_r4_experience_prepare import read,ref,sha,write


def lines(path):return [json.loads(s)for s in path.read_text().splitlines()]


def pose(x,R):
    p=np.eye(4);p[:3,3]=x;p[:3,:3]=np.asarray(R).reshape(3,3);return p


def capsule_sphere(EEF,T_tcp_geom,radius,half_length,centers,object_radius,uncertainty):
    """Only supplied robot/vision estimates; no object truth or simulator access."""
    centers=np.asarray(centers,np.float64)
    if not len(centers):return None
    values=[]
    for T in EEF:
        g=T@T_tcp_geom;axis=g[:3,2]
        a=g[:3,3]-half_length*axis;b=g[:3,3]+half_length*axis
        u=np.clip(((centers-a)@(b-a))/np.dot(b-a,b-a),0,1)
        d=np.linalg.norm(centers-(a+u[:,None]*(b-a)),axis=1)-radius-object_radius-uncertainty
        values.append(float(d.min()))
    return min(values)


def visual_set(rgb,K,T_world_camera,plane_z,half_size,table_lo,table_hi):
    """Fixed geometric/color baseline. Static fixture/size priors, no target pose."""
    assert rgb.shape==(256,256,3)and rgb.dtype==np.uint8
    red,green,blue=rgb.astype(float).transpose(2,0,1)
    mask=(blue>=60)&(blue>=1.3*red)&(blue>=1.15*green)&(blue-red>=20)
    labels,count=ndimage.label(mask);sizes=np.bincount(labels.ravel());found=[]
    for i in range(1,count+1):
        if not 6<=sizes[i]<=.4*mask.size:continue
        yy,xx=np.nonzero(labels==i);pixel=np.array([xx.mean(),yy.mean(),1.])
        ray=T_world_camera[:3,:3]@np.linalg.solve(K,pixel)
        if abs(ray[2])<1e-10:continue
        depth=(plane_z-T_world_camera[2,3])/ray[2]
        if depth<=0:continue
        center=T_world_camera[:3,3]+depth*ray
        if np.any(center[:2]<table_lo)or np.any(center[:2]>table_hi):continue
        expected_area=(K[0,0]*2*max(half_size)/depth)**2
        ratio=float(sizes[i]/expected_area)
        if not .1<=ratio<=4.:continue
        found.append(dict(center=center.tolist(),pixels=int(sizes[i]),area_ratio=ratio))
    return found


def compiler(adapter,spec,query,inputs,meta,sample_by_end,boundaries,wire_base):
    history=[];previous_two=[sample_by_end[meta['native_step']-25],sample_by_end[meta['native_step']]]
    for sample in previous_two:
        b=boundaries.get(sample['native_end_step'])
        if b is None:
            assert int(query.name)==0 and sample['native_end_step']==5678
            T=matrix10(sample['target_endpoint_EEF10'])
        else:T=pose(b['accepted_pose7'][:3],Rotation.from_quat(b['accepted_pose7'][3:7]).as_matrix())
        history.append(dict(end_native_step=sample['native_end_step'],pose=T))
    with(adapter.output/'MOBILE_SAMPLES.private.jsonl').open('x')as stream:
        for x in previous_two:stream.write(json.dumps(x)+'\n')
    adapter.reference_history=history;adapter.base_pose_hold=wire_base
    prepared=dict(observation=SimpleNamespace(values_for=lambda pin:inputs),metadata=meta,previous_reference=meta['previous_reference'])
    actual=np.linalg.inv(inputs['policy_from_world'])@matrix10(inputs['state_eef10'])
    q=read(query/'QUERY_ACTUAL.private.json')
    program,evidence,_=compile_link(adapter,prepared,dict(tcp=actual),inputs['accepted_reference_TCP'],dict(action=q['action']))
    references=np.stack([matrix10(program.preview(k)[1])for k in range(10)])
    # Forecast only: hold today's observed tracking offset constant, never write it.
    estimated=references.copy();ref_now=inputs['accepted_reference_TCP']
    estimated[:,:3,3]+=actual[:3,3]-ref_now[:3,3]
    estimated[:,:3,:3]=actual[:3,:3]@ref_now[:3,:3].T@references[:,:3,:3]
    return estimated,q


def model_info(spec,first):
    path=Path(spec['model_path']);assert sha(path)==spec['frozen_files'][spec['model_path']]
    model=mujoco.MjModel.from_binary_path(str(path));data=mujoco.MjData(model)
    assert int(model.geom_type[73])==int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    assert model.geom_bodyid[73]==model.site_bodyid[model.site('x5_ee').id]
    data.qpos[:]=first['qpos'];mujoco.mj_fwdPosition(model,data)
    tcp=pose(data.site_xpos[model.site('x5_ee').id],data.site_xmat[model.site('x5_ee').id])
    T=np.linalg.inv(tcp)@pose(data.geom_xpos[73],data.geom_xmat[73])
    return model,data,T


def oracle(model,data,sample):
    data.qpos[:]=sample['qpos'];mujoco.mj_fwdPosition(model,data)
    return float(mujoco.mj_geomDistance(model,data,73,79,.5,None))


def run(root):
    output=root/'V97/R0_CPU_01';assert not output.exists();output.mkdir(mode=0o700)
    natural=read(root/'V96/VALUE_SCENE_SUPPORT_01/EPISODES_WITH_ADMISSION.json');assert len(natural)==8
    teacher=read(root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20/MANIFEST.json')['selected']
    records=[];queries_out=[];rig=None;max_body_rig_error=0.;max_wrist_rig_error=0.;geometry=[]
    with forbid_integration(mujoco)as effects:
        for episode in natural:
            rp=Path(episode['result']['path']);assert sha(rp)==episode['result']['sha256']
            result=read(rp);spec=read(rp.parent/'EXECUTION_SPEC.json');native=rp.parent/'native-01'
            samples=lines(native/'MOBILE_SAMPLES.private.jsonl');ends={x['native_end_step']:x for x in samples}
            model,data,T_tcp_geom=model_info(spec,samples[0]);distances={x['native_end_step']:oracle(model,data,x)for x in samples}
            terminal=result['actual_native_integrations']
            if result['unsafe']:
                final=None
                with(native/'physics.jsonl').open()as stream:
                    for line in stream:
                        x=json.loads(line)
                        if x.get('kind')=='sample'and x.get('step')==terminal:final=x
                assert final is not None;distances[terminal]=oracle(model,data,final)
            commands=lines(native/'COMMANDS.private.jsonl')
            bounds={x['native_step']:x for x in commands if x.get('phase')=='mobile-accepted-boundary-050'}
            wire_base=next(np.asarray(e['poses'][0][7:])for x in commands if x.get('phase')=='installed'
                           for e in x['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
            radius,half_length=map(float,model.geom_size[73,:2]);half=np.asarray(spec['multitask_geometry']['object_half_sizes']['blue'])
            # Static tabletop calibration from the existing fixture, not dynamic object pose.
            data.qpos[:]=samples[0]['qpos'];mujoco.mj_fwdPosition(model,data)
            table_lo=data.geom_xpos[1,:2]-model.geom_size[1,:2];table_hi=data.geom_xpos[1,:2]+model.geom_size[1,:2]
            plane=spec['multitask_geometry']['table_top_world_z']+half[2]
            current=[]
            for query in sorted((native/'g7-queries').iterdir(),key=lambda p:int(p.name)):
                meta=read(query/'INPUT_META.private.json');tick=meta['native_step'];sample=ends[tick]
                assert sha(query/'INPUT.npz')==meta['input']['sha256']
                with np.load(query/'INPUT.npz',allow_pickle=False)as f:inputs={k:f[k].copy()for k in f}
                actual=np.linalg.inv(inputs['policy_from_world'])@matrix10(inputs['state_eef10'])
                mount=np.asarray(sample['measured_MPC_mount']);cal=meta['camera_calibration']
                local_body=np.linalg.inv(mount)@np.asarray(cal['body_rgb']['T_world_optical'])
                local_wrist=np.linalg.inv(actual)@np.asarray(cal['wrist_rgb']['T_world_optical'])
                if rig is None:rig=dict(body=local_body.copy(),wrist=local_wrist.copy(),calibration_input=ref(query/'INPUT_META.private.json'))
                max_body_rig_error=max(max_body_rig_error,float(abs(local_body-rig['body']).max()))
                max_wrist_rig_error=max(max_wrist_rig_error,float(abs(local_wrist-rig['wrist']).max()))
                target_set=[]
                if float(inputs['previous_width_m'])>.030:
                    target_set=visual_set(inputs['body_rgb'],np.asarray(cal['body_rgb']['K']),mount@rig['body'],plane,half,table_lo,table_hi)
                work=output/(episode['id']+'_'+query.name);work.mkdir(mode=0o700)
                estimated,q=compiler(SimpleNamespace(spec=spec,output=work),spec,query,inputs,meta,ends,bounds,wire_base)
                centers=[x['center']for x in target_set]
                predictions={str(mm):capsule_sphere(estimated,T_tcp_geom,radius,half_length,centers,float(np.linalg.norm(half)),mm/1000.)for mm in [0,10,20]}
                # Truth is evaluated only after every causal prediction above.
                obj=np.asarray(sample['object_pose'])[:3,3]
                errors=[float(np.linalg.norm(np.asarray(p)-obj))for p in centers]
                future=[d for step,d in distances.items()if tick<step<=min(tick+250,terminal)]
                row=dict(episode=episode['id'],query=int(query.name),native_tick=tick,
                    camera_rig_source='FIXED_SIM_RIG_WITH_CURRENT_CONTROLLER_MOUNT_OR_OBSERVED_EEF_NO_DYNAMIC_OBJECT_TRUTH',
                    body_visual_candidates=len(centers),visual_position_set=target_set,
                    predicted_P10_lower_clearance_m_by_unproven_uncertainty_mm=predictions,
                    true_sampled_future_min_distance_m=min(future)if future else None,
                    true_current_distance_m=distances[tick],evaluation_only_closest_visual_candidate_error_m=min(errors)if errors else None,
                    evaluation_only_actual_contact_in_next_P10=bool(result['unsafe']and tick<terminal<=tick+250),
                    actual_STOP_tick=terminal if result['unsafe']else None,
                    no_reference_or_guard_write=True,query_input=meta['input'])
                current.append(row);queries_out.append(row)
            bymargin={}
            for mm in ['0','10','20']:
                confusion=Counter();leads=[];unknown=0
                for row in current:
                    d=row['predicted_P10_lower_clearance_m_by_unproven_uncertainty_mm'][mm]
                    if d is None:unknown+=1;continue
                    alert=d<=0;truth=row['evaluation_only_actual_contact_in_next_P10']
                    confusion['TP'if alert and truth else'FP'if alert else'FN'if truth else'TN']+=1
                    if alert and row['actual_STOP_tick']is not None:leads.append(.002*(terminal-row['native_tick']))
                bymargin[mm]=dict(confusion=dict(confusion),unknown=unknown,first_alert_lead_to_recorded_STOP_s=max(leads,default=None))
            geometry.append(dict(scene_SHA256=sha(Path(spec['model_path'])),capsule_radius_m=radius,capsule_half_length_m=half_length,T_tcp_wrist_geom=T_tcp_geom.tolist()))
            records.append(dict(episode=episode['id'],family=episode['family'],behavior=episode['behavior'],queries=len(current),unsafe=result['unsafe'],
                actual_STOP_tick=terminal if result['unsafe']else None,oracle_min_recorded_clearance_m=min(distances.values()),
                visual_set_available_queries=sum(x['body_visual_candidates']>0 for x in current),
                vision_candidate_error_m=[x['evaluation_only_closest_visual_candidate_error_m']for x in current if x['body_visual_candidates']],
                risk_by_unproven_margin_mm=bymargin))
        teacher_rows=[]
        for ep in teacher:
            rp=Path(ep['case'])/'RESULT.private.json';assert sha(rp)==ep['result_sha256'];spec=read(rp.parent/'EXECUTION_SPEC.json')
            samples=lines(rp.parent/'native-01/MOBILE_SAMPLES.private.jsonl');model,data,T=model_info(spec,samples[0])
            values=[oracle(model,data,x)for x in samples if x['native_start_step']>=5703]
            teacher_rows.append(dict(episode=ep['episode'],family=ep['family'],sampled_atoms=len(values),
                                     oracle_min_recorded_clearance_m=min(values),neural_or_vision_predictions=0))
    assert not effects and len(queries_out)==580 and len(teacher_rows)==20
    with(output/'RISK_QUERY_DIAGNOSTICS.private.jsonl').open('x')as f:
        for row in queries_out:f.write(json.dumps(row)+'\n')
    write(output/'NATURAL_EPISODES.private.json',records)
    write(output/'ROBOT_CAMERA_CALIBRATION.private.json',dict(body=rig['body'].tolist(),wrist=rig['wrist'].tolist(),source=rig['calibration_input'],geometry=geometry))
    public=dict(schema='V97_R0_EXISTING_GEOMETRY_AND_VISION_SHADOW_CPU',client_date_sgt='2026-12-01',source_SHA256=sha(Path(__file__)),
        natural_episodes=8,natural_queries=580,Teacher_episodes=20,Teacher_oracle_rows=teacher_rows,
        natural_summary=[{k:v for k,v in x.items()if k!='vision_candidate_error_m'}for x in records],
        observed_camera_rig_max_abs_error=dict(body=max_body_rig_error,wrist=max_wrist_rig_error),
        wrist_geom_same_rigid_body_as_TCP=True,
        state_provenance=dict(actual_EEF='EXISTING_REAL_OBSERVATION_PACKET',base_pose='CONTROLLER_MEASURED_MPC_MOUNT_SIM_API_NOT_HARDWARE_QUALIFIED',
          arm_q_qvel='ARCHIVED_MJ_QPOS_QVEL_ORACLE_NOT_YET_A_NEW_ACTOR_PORT',previous_EEF='ACTUAL_ACK_CONSUMER_KNOT_NOT_SELECTED_POLICY_ID',
          base_velocity='CAUSAL_PAST_MPC_POSE_DIFFERENCE_CANDIDATE_NOT_NEW_NATIVE_QUALIFICATION'),
        restoration=dict(full_controller_state_restore_proven=False,serialized_selected_policy=False,full_gait_filter_history=False,
          proposed_alternative='NEW_LIVE_WORLD_CONTINUOUS_OWNER_STUDENT_TEACHER_HANDOFF_AT_REAL_PAUSE_NO_TELEPORT',qualification='NOT_RUN'),
        calibration_and_old_contact_cases_are_development_not_independent_validation=True,
        visual_planar_prior_only_open_gripper=True,nominal_object_size_and_table_plane_are_static_fixture_calibration=True,
        uncertain_vision_returns_UNKNOWN_not_safe=True,uncertainty_grid_is_not_verified_error_bound=True,
        static_sampled_Oracle_is_not_continuous_collision_certificate=True,
        actual_predictive_abort_or_handoff_STOP_latency_qualification=False,
        no_AG1_or_guard_replacement=True,no_F9_state_feature_change=True,
        model_calls=0,optimizer_updates=0,physics_ticks=0,camera_renders=0,command_writes=0)
    errors=[v for x in records for v in x['vision_candidate_error_m']]
    public['evaluation_only_visual_set_error_summary_m']=dict(n=len(errors),median=float(np.median(errors))if errors else None,
        p95=float(np.quantile(errors,.95))if errors else None,maximum=max(errors,default=None))
    write(output/'PUBLIC_ACTUAL.json',public)
    print(json.dumps(dict(queries=580,Teacher=20,rig_error=public['observed_camera_rig_max_abs_error'],vision=public['evaluation_only_visual_set_error_summary_m'],
        cases=[dict(id=x['episode'],vision=x['visual_set_available_queries'],risk=x['risk_by_unproven_margin_mm'])for x in records])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
