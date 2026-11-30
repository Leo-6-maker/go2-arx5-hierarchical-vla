"""Historical actuator-response and tracking diagnostics; no FK, simulation or neural fitting."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from v94_r4_experience_prepare import read,ref,sha,write

CHANNELS=['vx_yaw_world','vy_yaw_world','wz_body','mount_height','pitch','roll']
LIMITS=np.asarray([1.5,1.,2.,.05,.3,.2])


def stamp(msg):
    s=msg['header']['stamp'];return float(s['sec'])+1e-9*float(s['nanosec'])


def measure(sample):
    M=np.asarray(sample['measured_MPC_mount']);yaw,pitch,roll=Rotation.from_matrix(M[:3,:3]).as_euler('ZYX')
    # Current archived free-joint state, not future differentiated positions.
    v=np.asarray(sample['qvel']);imu=np.asarray([-.02557,0.,.04232])
    imu_world_velocity=v[:3]+M[:3,:3]@np.cross(v[3:6],imu)
    c,s=np.cos(yaw),np.sin(yaw);xy=np.array([[c,s],[-s,c]])@imu_world_velocity[:2]
    return np.asarray([xy[0],xy[1],v[5],M[2,3],pitch,roll],np.float64)


def summary(values):
    a=np.asarray(values,np.float64)
    return dict(n=len(a),RMSE=np.sqrt(np.mean(a*a,axis=0)).tolist(),MAE=np.mean(abs(a),axis=0).tolist(),
        abs_p95=np.quantile(abs(a),.95,axis=0).tolist())if len(a)else dict(n=0)


def run(root):
    output=root/'V98/EXECUTION_REPLAY_01';assert not output.exists()
    src=read(root/'V98/INPUT/SOURCE_SNAPSHOT_ACTUAL.json')['historical_sysid']['channels']
    cfg=[src[k]for k in ['vx','vy','wz','height','pitch','roll']]
    natural=read(root/'V96/VALUE_SCENE_SUPPORT_01/EPISODES_WITH_ADMISSION.json')
    natural=natural if isinstance(natural,list)else natural['episodes']
    tm=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20/MANIFEST.json'
    teachers=read(tm)['selected'];assert len(natural)==8 and len(teachers)==20
    roster=[]
    for e in natural:roster.append(dict(id=e['id'],kind='NATURAL',family=e['family'],behavior=e['behavior'],case=Path(e['result']['path']).parent,result_SHA256=e['result']['sha256']))
    for e in teachers:roster.append(dict(id=e['episode'],kind='TEACHER',family=e['family'],behavior='ORIGINAL_KNOWN_TEACHER',case=Path(e['case']),result_SHA256=e['result_sha256']))
    global_errors={};records=[];private=[];firstOrder_training_fits=0
    for e in roster:
        case=e['case'];rp=case/'RESULT.private.json';assert sha(rp)==e['result_SHA256']
        result=read(rp);spec=read(case/'EXECUTION_SPEC.json');native=case/'native-01'
        assert spec['collection_split']=='TRAIN'and result['shutdown_clean']
        samples=[json.loads(line)for line in(native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
        samples=[x for x in samples if x['native_end_step']>=5703 and x['ticks']==25 and x['safety_valid']]
        samples.sort(key=lambda s:s['native_end_step']);by_tick={x['native_end_step']:x for x in samples}
        commands=[];last_arm=None;ambiguous=0;velocity_msgs=[]
        with(native/'ROS_CONSUMPTION.private.jsonl').open()as f:
            for line in f:
                r=json.loads(line);k=r['topic_key'];msg=r['message']
                if k=='arm_request':last_arm=(stamp(msg),r['received_monotonic_s'])
                elif k=='base_command':
                    if last_arm is None or not 0<=r['received_monotonic_s']-last_arm[1]<=.020:
                        ambiguous+=1;continue
                    u=np.asarray(msg['data'],np.float64)
                    if u.shape!=(6,)or not np.isfinite(u).all():raise ValueError('ACTUAL_BASE_COMMAND_SHAPE')
                    commands.append((last_arm[0],u.copy(),r['received_monotonic_s']))
        # Associate only with the preceding stamped arm message, never a future stamp.
        # This is an archive join hypothesis, not an actual driver command ACK.
        commands.sort(key=lambda x:(x[0],x[2]));ct=np.asarray([c[0]for c in commands]);cu=np.asarray([c[1]for c in commands])
        errors={};rows=[];tracking=[];jaw=[];base=[];commands_bound=0;clip_count=np.zeros(6,int)
        boundaries={}
        with(native/'COMMANDS.private.jsonl').open()as f:
            for line in f:
                j=json.loads(line)
                if j.get('phase')=='mobile-accepted-boundary-050':boundaries[j['native_step']]=j
        for sample in samples:
            tick=sample['native_end_step'];t=tick*.002;y=measure(sample)
            index=np.searchsorted(ct,t+1e-9,side='right')-1
            if index<0 or t-ct[index]>.0500001:continue
            u=np.clip(cu[index],-LIMITS,LIMITS);clip_count+=(u!=cu[index]);commands_bound+=1
            if tick in boundaries:
                ref=np.asarray(boundaries[tick]['accepted_pose7']);tracking.append(1000*(np.asarray(sample['actual_TCP'])[:3,3]-ref[:3]))
            jaw.append(.044*sample['installed_EEF10'][9]);base.append(y[[3,4,5]])
            for dt in [25,75,250]:
                if tick+dt not in by_tick:continue
                future=by_tick[tick+dt]
                # Reject gaps or post-terminal tails; all supervision is real complete atoms.
                if any(k not in by_tick for k in range(tick+25,tick+dt+1,25)):continue
                truth=measure(future);h=.002*dt
                persistence=y.copy();historical=y.copy()
                for ch,config in enumerate(cfg):
                    delay=config['delay'];tt=np.arange(0,h,.050)
                    for k in tt:
                        # Delayed command comes only from actual past; unknown future held current.
                        qtime=t+k-delay;j=np.searchsorted(ct,min(t,qtime)+1e-9,side='right')-1
                        if j<0:break
                        ui=np.clip(cu[j],-LIMITS,LIMITS)[ch]
                        historical[ch]=config['bias']+config['gain']*ui+(historical[ch]-config['bias']-config['gain']*ui)*np.exp(-.050/config['timeConstant'])
                errs=dict(persistence=truth-persistence,historical_first_order=truth-historical)
                for name,err in errs.items():
                    errors.setdefault((dt,name),[]).append(err)
                    global_errors.setdefault((e['kind'],e['family'],dt,name),[]).append(err)
                rows.append(dict(native_tick=tick,horizon_ticks=dt,state=y.tolist(),command_raw=cu[index].tolist(),
                    command_after_known_config_clip=u.tolist(),command_stamp_s=float(ct[index]),label=truth.tolist(),
                    persistence=persistence.tolist(),historical_first_order=historical.tolist()))
        individual=[dict(horizon_ms=dt*2,model=name,metrics=summary(v))for(dt,name),v in sorted(errors.items())]
        report=dict(id=e['id'],kind=e['kind'],family=e['family'],behavior=e['behavior'],scene_SHA256=sha(Path(spec['model_path'])),
            result_SHA256=sha(rp),sampled_atoms=len(samples),causally_joined_command_anchors=commands_bound,
            unpaired_base_messages=ambiguous,joined_raw_base_commands_outside_known_config_limits=clip_count.tolist(),
            actual_consumed_jaw_min_max_m=[min(jaw),max(jaw)]if jaw else None,
            tracking_error_actual_minus_receiver_reference_mm=summary(tracking),forecast=individual,
            task_success=(result.get('detail')or{}).get('task_success'),unsafe=result['unsafe'],technical_failure=result['technical_failure'])
        records.append(report);private.append(dict(id=e['id'],case=str(case),rows=rows))
        print('V98_ARCHIVE_EPISODE',e['id'],len(samples),len(rows),flush=True)
    assert len(records)==28
    output.mkdir(mode=0o700)
    write(output/'FORECAST_ROWS.private.json',private)
    public=dict(schema='SLA_V98_EXISTING_EPISODE_EXECUTOR_RESPONSE_ACTUAL',client_date_sgt='2026-12-01',
        source_SHA256=sha(Path(__file__)),episodes=records,channels=CHANNELS,units=['m/s','m/s','rad/s','m','rad','rad'],
        horizons_ms=[50,150,500],aggregate=[dict(kind=k[0],family=k[1],horizon_ms=k[2]*2,model=k[3],metrics=summary(v))for k,v in sorted(global_errors.items())],
        historical_model_reused_no_refit=True,known_clipping_applied_to_command_hypothesis=True,
        command_join='BASE_MESSAGE_ASSOCIATED_TO_PRECEDING_ARM_HEADER_WITHIN20MS_AND_NO_FUTURE_STAMP; NOT_EXACT_DRIVER_ACK',
        current_state_velocity='ARCHIVED_QVEL_WITH_RIGID_IMU_LEVER_ARM_AND_YAW_FRAME; NOT_A_NEW_DEPLOYMENT_PORT',
        prediction='FIRST_ORDER_NOMINAL_ONLY_INITIALIZED_FROM_ACTUAL_STATE_AND_PAST_COMMANDS; FUTURE_COMMAND_HELD_CURRENT',
        omitted_historical_gait_residual_and_unknown_controller_memory=True,
        no_claim_of_sysid_causality_or_universal_height_gain=True,
        no_training_or_actor_advantage_labels=True,no_partial_STOP_future_labels=True,
        new_model_calls=0,optimizer_updates=0,physics_ticks=0,static_FK_calls=0,camera_renders=0,
        no_actual_controller_or_observer_deployment=True)
    write(output/'PUBLIC_ACTUAL.json',public)
    print('V98_REPLAY_COMPLETE_28_EPISODES_NO_NEW_PHYSICS_OR_FIT',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
