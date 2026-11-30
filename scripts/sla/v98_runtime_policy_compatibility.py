"""Archived ROS-policy compatibility, not a selected-policy ID or causal delay test."""
import argparse
from collections import deque
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from v94_r4_experience_prepare import read,ref,sha,write


def interpolate(t,a,when):
    i=int(np.searchsorted(t,when,side='right'))
    if i==0:return a[0]
    if i==len(t):return a[-1]
    u=(when-t[i-1])/(t[i]-t[i-1]);return a[i-1]*(1-u)+a[i]*u


def distribution(a):
    return dict(n=len(a),median=float(np.median(a)),p95=float(np.quantile(a,.95)),maximum=float(max(a)),
        compatible_at_1e_5_fraction=float(np.mean(np.asarray(a)<=1e-5)))if a else dict(n=0)


def run(root):
    start=time.monotonic();out=root/'V98/POLICY_COMPATIBILITY_01';assert not out.exists()
    old=read(root/'V98/EXECUTION_REPLAY_01/PUBLIC_ACTUAL.json')['episodes']
    paths={e['id']:Path(e['case'])for e in read(root/'V98/EXECUTION_REPLAY_01/FORECAST_ROWS.private.json')}
    selected=[e for e in old if e['kind']=='NATURAL']
    selected+=[next(e for e in old if e['kind']=='TEACHER'and e['family']==f)for f in ['F1','F2']]
    selected.append(dict(id='V97_D9_F1_CLOCK_SUCCESSOR_01',kind='D9_ASSISTED',family='F1'))
    paths[selected[-1]['id']]=root/'V98/D9_ENTRY_01/V97_D9_F1_CLOCK_SUCCESSOR_01'
    records=[]
    for ep in selected:
        case=paths[ep['id']];native=case/'native-01';cache=deque(maxlen=32);errors={};last_arm=None;controller_types=set()
        for line in(native/'ROS_CONSUMPTION.private.jsonl').open():
            m=json.loads(line);k=m['topic_key'];msg=m['message']
            if k=='policy':
                controller_types.add(msg['controller_type']);t=np.asarray(msg['time_trajectory']);s=np.asarray([x['value']for x in msg['state_trajectory']]);u=np.asarray([x['value']for x in msg['input_trajectory']])
                if len(t)>1 and s.shape==(len(t),12)and u.shape==(len(t),12)and np.all(np.diff(t)>0):cache.append((t,s,u))
            elif k=='arm_request':
                h=msg['header']['stamp'];when=h['sec']+h['nanosec']*1e-9
                if when<11.406-1e-8:continue
                positions=np.asarray(msg['points'][-1]['positions']);velocities=np.asarray(msg['points'][-1]['velocities'])
                causal=[p for p in cache if p[0][0]<=when+.0100001 and p[0][-1]>=when]
                if not causal:continue
                for delay in [.01,.15,.30]:
                    err=min(np.linalg.norm(positions-np.clip(interpolate(t,s,when+delay)[6:],-3.2,3.7))for t,s,u in causal)
                    errors.setdefault('arm_position_lookahead_'+str(delay)+'s',[]).append(err)
                if np.linalg.norm(velocities)>1e-6:
                    for decay in [.4,1.]:
                        err=min(np.linalg.norm(velocities-decay*interpolate(t,u,when+.01)[6:])for t,s,u in causal)
                        errors.setdefault('arm_feedforward_velocity_factor_'+str(decay),[]).append(err)
                last_arm=(when,m['received_monotonic_s'],causal)
            elif k=='base_command'and last_arm is not None:
                when,receipt,causal=last_arm
                if not 0<=m['received_monotonic_s']-receipt<=.020:continue
                actual=np.asarray(msg['data'])[3:6]
                for delay in [.01,.15,.30]:
                    for frame in ['IMU_VERTICAL_OFFSET','TRUNK_ROTATED_OFFSET']:
                        differences=[]
                        for t,s,u in causal:
                            pose=interpolate(t,s,when+delay)
                            offset=.05768 if frame=='IMU_VERTICAL_OFFSET'else (Rotation.from_euler('ZYX',pose[3:6]).as_matrix()@np.array([.05,0,.1]))[2]
                            prediction=np.r_[pose[2]-offset-.3,pose[4:6]]
                            differences.append(float(np.linalg.norm(prediction-actual)))
                        errors.setdefault('base_pose_lookahead_'+str(delay)+'s_'+frame,[]).append(min(differences))
            assert time.monotonic()-start<7200
        coordinates=[];imu_heights=[];trunk_heights=[]
        for line in(native/'MOBILE_SAMPLES.private.jsonl').open():
            s=json.loads(line)
            if s['native_end_step']<5703 or not s['safety_valid']:continue
            q=np.asarray(s['qpos']);R=Rotation.from_quat(q[[4,5,6,3]]).as_matrix();M=np.asarray(s['measured_MPC_mount'])
            coordinates.append(float(np.linalg.norm(M[:3,3]-(q[:3]+R@np.array([.05,0,.1])))))
            imu_heights.append(q[2]+(R@np.array([-.02557,0,.04232]))[2]);trunk_heights.append(q[2])
        records.append(dict(id=ep['id'],kind=ep['kind'],family=ep['family'],result=ref(case/'RESULT.private.json'),
            policy_message_controller_types=sorted(controller_types),compatibility={k:distribution(v)for k,v in errors.items()},
            measured_MPC_mount_vs_trunk_rigid_offset_error_m=distribution(coordinates),
            actual_trunk_height_range_m=[min(trunk_heights),max(trunk_heights)],
            actual_IMU_height_range_m=[min(imu_heights),max(imu_heights)]))
        print('POLICY_COMPATIBILITY',ep['id'],len(errors),flush=True)
    out.mkdir(mode=0o700)
    write(out/'PUBLIC_ACTUAL.json',dict(schema='V98_ARCHIVED_POLICY_AND_ACTUATOR_COMPATIBILITY_ACTUAL',source=ref(Path(__file__)),
        episodes=records,archived_prior_received_policies_max32=True,
        no_future_policy_messages_used=True,controller_selected_policy_ID='NOT_EXPORTED',
        minimum_over_observed_candidates_not_proof_of_actual_selected_identity=True,
        tolerance=1e-5,lookahead_hypotheses_s=[.01,.15,.30],
        base_command_timestamp_is_preceding_arm_join_hypothesis_not_ACK=True,
        no_identified_causal_response_delay_or_counterfactual_controller_improvement=True,
        rigid_coordinate_transform_not_new_articulated_static_FK_audit=True,
        no_WBC_or_observer_build_or_deployment=True,new_physics_ticks=0,new_neural_calls=0,optimizer_updates=0,
        CPU_wall_seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
