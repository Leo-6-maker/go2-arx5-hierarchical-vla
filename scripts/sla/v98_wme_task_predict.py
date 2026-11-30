"""Fixed-lambda scene-held-out executor prediction from pre-execution P10.

TRAIN development only; ACK is used to audit labels and not as a feature. No
model/renderer/physics calls. The archived measured joint coordinates are read
through metadata only, without FK. No future base command enters the input.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time
import numpy as np
from scipy.spatial.transform import Rotation
from v94_r4_experience_prepare import read,ref,sha,write
from v98_execution_replay import measure,summary


def rot(pose):
    return Rotation.from_quat(pose[3:]).as_matrix()


def pose_delta(a,b):
    return np.r_[b[:3,3]-a[:3,3],Rotation.from_matrix(b[:3,:3]@a[:3,:3].T).as_rotvec()]


def pose7(x):
    T=np.eye(4);T[:3,:3]=rot(x);T[:3,3]=x[:3];return T


def fit(X,Y,train,test):
    mean=X[train].mean(0);scale=X[train].std(0);scale=np.maximum(scale,1e-6)
    A=np.c_[np.ones(train.sum()),(X[train]-mean)/scale]
    B=np.c_[np.ones(test.sum()),(X[test]-mean)/scale]
    penalty=np.eye(A.shape[1]);penalty[0,0]=0
    coef=np.linalg.solve(A.T@A+penalty,A.T@Y[train])
    assert np.isfinite(coef).all()
    return B@coef


def metrics(e):
    a=np.asarray(e)
    return dict(n=len(a),TCP_position_RMSE_m=float(np.sqrt(np.mean(np.sum(a[:,:3]**2,axis=1)))),
        TCP_rotation_RMS_rad=float(np.sqrt(np.mean(np.sum(a[:,3:6]**2,axis=1)))),
        base_height_RMSE_m=float(np.sqrt(np.mean(a[:,6]**2))),
        base_pitch_roll_RMSE_rad=np.sqrt(np.mean(a[:,7:9]**2,axis=0)).tolist(),
        measured_jaw_RMSE_m=float(np.sqrt(np.mean(a[:,9]**2))),
        TCP_tracking_position_RMSE_m=float(np.sqrt(np.mean(np.sum(a[:,10:13]**2,axis=1)))),
        TCP_tracking_rotation_RMS_rad=float(np.sqrt(np.mean(np.sum(a[:,13:16]**2,axis=1)))),
        channels=summary(a))


def prepare(root):
    out=root/'V98/WM_E_TASK_01';assert not out.exists();out.mkdir(mode=0o700)
    gate=read(root/'V98/WM_E_RIDGE_01/PUBLIC_ACTUAL.json')
    write(out/'PRESPEC_BEFORE_RESULTS.json',dict(schema='V98_NIGHT_WME_FIXED_B2_B3_PRESPEC',
        epoch=time.time(),source=ref(Path(__file__)),protected_scenes=gate['excluded_protected_scene_SHA256'],
        used_scene_count=14,all_original_TRAIN_only=True,
        horizons_ms=[50,150,500],split='LEAVE_ONE_WHOLE_SCENE_OUT_ALL_EPISODES_GROUPED',
        ridge_lambda=1.,hyperparameter_search_trials=0,standardization_fit_train_only=True,
        shared_mask_all_four_models=True,
        B0='PERSISTENCE_OF_PHYSICAL_STATE_RESIDUAL_COMPUTED_AGAINST_KNOWN_FUTURE_CANDIDATE',
        B1='IDEAL_COMPILED_REFERENCE_TRACKING_BASE_PERSISTENCE_AND_PREVIOUS_JAW_REFERENCE',
        B2='CURRENT_TCP_POSITION_ROTATION_MEASURED_JAW_PREEXECUTION_CANDIDATE_DELTA_POSE_AND_PREVIOUS_JAW_REFERENCE',
        B3='B2_PLUS_CURRENT_BASE_HEIGHT_PITCH_ROLL_VELOCITY_AND_PAST50MS_POSE_JAW_REFERENCE_AND_CURRENT_TRACKING_RESIDUAL_PREVIOUS_JAW',
        targets='DELTA_TCP6_DELTA_BASE3_DELTA_MEASURED_JAW1_FUTURE_TCP_TRACKING_RESIDUAL6',
        primary='500ms_TCP_position_RMSE_m',mechanism_gate=dict(relative_improvement_at_least=.10,family_degradation_at_most=.10),
        evaluation_is_development_scene_CV_not_independent_release=True,
        overlapping_windows_not_independent_trials=True,no_neural_or_physical_or_GPU_effects=True))


def run(root):
    begin=time.monotonic();out=root/'V98/WM_E_TASK_01';contract=read(out/'PRESPEC_BEFORE_RESULTS.json')
    assert sha(Path(__file__))==contract['source']['sha256'] and not(out/'PUBLIC_ACTUAL.json').exists()
    # Limit this independent CPU work, not the original native process tree.
    allowed=sorted(__import__('os').sched_getaffinity(0));__import__('os').sched_setaffinity(0,set(allowed[-2:]))
    resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
    meta=read(root/'V98/EXECUTION_REPLAY_01/PUBLIC_ACTUAL.json')['episodes']
    cases={e['id']:e for e in read(root/'V98/EXECUTION_REPLAY_01/FORECAST_ROWS.private.json')}
    protected=set(contract['protected_scenes']);records=[];support=[];miss=Counter()
    # Metadata access only; do not allocate MjData, call FK, render or step.
    import mujoco
    for ep in meta:
        if ep['scene_SHA256']in protected:continue
        case=Path(cases[ep['id']]['case']);native=case/'native-01';spec=read(case/'EXECUTION_SPEC.json')
        assert spec['collection_split']=='TRAIN'
        model=mujoco.MjModel.from_binary_path(spec['model_path'])
        jaw_indices=[int(model.jnt_qposadr[model.joint(n).id])for n in ['task_left_slide','task_right_slide']]
        samples={}
        for line in(native/'MOBILE_SAMPLES.private.jsonl').open():
            s=json.loads(line)
            if s['ticks']==25 and s['safety_valid']and s['native_end_step']>=5703:samples[s['native_end_step']]=s
        boundaries={};installed={}
        for line in(native/'COMMANDS.private.jsonl').open():
            c=json.loads(line)
            if c.get('phase')=='mobile-accepted-boundary-050':boundaries[c['native_step']]=c
            if c.get('phase')=='installed':
                items=[x for x in c['evidence']if x.get('kind')=='installed'and len(x['poses'][0])==7]
                if items:installed[c['wire_sha256']]=items[0]
        before=len(records);query_rows=[]
        if ep['kind']=='NATURAL':
            for qp in sorted((native/'g7-queries').glob('*/QUERY_ACTUAL.private.json')):
                mp=qp.parent/'INPUT_META.private.json'
                if not mp.exists():miss['missing_input_meta']+=1;continue
                query_rows.append((read(mp),read(qp)))
        else:
            for q in read(native/'LIVE_DATA/QUERIES.private.json'):
                intervals=q['intervals']
                valid=bool(q['actual_elapsed_prefix_ticks']==250 and q['partial_interval_ticks']==0 and len(intervals)==10
                    and all(a['confirmed_ticks']==25 for a in intervals))
                actual=dict(full_P10=valid,full_H40_compiled=q['full_EEF_H40_planner_check'],confirmed_atoms=len(intervals),
                    native_start_step=q['native_step'],terminal_native_step=q['native_step']+q['actual_elapsed_prefix_ticks'],
                    confirmed_intervals=[dict(native_start_step=a['start_native_step'],native_end_step=a['end_native_step'],
                        wire_sha256=a['installed_reference_sha256'],accepted_boundary=a['boundary'])for a in intervals])
                query_rows.append((dict(native_step=q['native_step'],previous_reference=q['previous_confirmed_command']),actual))
        for m,actual in query_rows:
            t=m['native_step']
            if not(actual.get('full_P10')and actual.get('full_H40_compiled')and actual.get('confirmed_atoms')==10):miss['incomplete_P10']+=1;continue
            if t not in samples or t-25 not in samples or t not in boundaries or t-25 not in boundaries:miss['missing_current_or_past_safe_atom_and_reference']+=1;continue
            if actual['native_start_step']!=t or actual['terminal_native_step']!=t+250:miss['clock_mismatch']+=1;continue
            atoms=actual['confirmed_intervals'];candidate=installed.get(atoms[0]['wire_sha256'])
            if candidate is None:miss['no_preexecution_compiled_reference']+=1;continue
            if abs(candidate['observation_time_s']-t*.002)>1e-8 or abs(candidate['bound_start']-t*.002)>1e-8:miss['candidate_time_mismatch']+=1;continue
            if len(candidate['poses'])<11:miss['short_candidate']+=1;continue
            # All ten future references existed in the first installed wire.
            if any(a['native_start_step']!=t+25*i or a['native_end_step']!=t+25*(i+1)
                   or not a['accepted_boundary']['exact_receiver_knot']
                   or np.max(abs(np.asarray(candidate['poses'][i+1])-np.asarray(a['accepted_boundary']['accepted_pose7'])))>1e-7
                   for i,a in enumerate(atoms)):
                miss['future_reference_not_equal_preexecution_candidate']+=1;continue
            if any(t+k not in samples for k in range(25,251,25)):miss['missing_future_safe_atom']+=1;continue
            s=samples[t];past=samples[t-25];T=np.asarray(s['actual_TCP']);Tp=np.asarray(past['actual_TCP'])
            R=pose7(boundaries[t]['accepted_pose7']);Rp=pose7(boundaries[t-25]['accepted_pose7'])
            width=float(np.mean(np.asarray(s['qpos'])[jaw_indices]));old_width=float(np.mean(np.asarray(past['qpos'])[jaw_indices]))
            previous=float(m['previous_reference']['width_m']);state=measure(s);old_ref_width=.044*past['installed_EEF10'][9]
            current_pose=np.r_[T[:3,3],Rotation.from_matrix(T[:3,:3]).as_rotvec()]
            extension=np.r_[state[3:6],state[:3],pose_delta(Tp,T),width-old_width,
                pose_delta(Rp,R),previous-old_ref_width,pose_delta(R,T),previous]
            for horizon in [25,75,250]:
                future=samples[t+horizon];F=np.asarray(future['actual_TCP']);fs=measure(future)
                C=pose7(candidate['poses'][horizon//25]);atom=atoms[horizon//25-1]
                # Jaw command was recorded at consumption, not in the pose-only
                # installed wire. Never expose it to a deployment-style feature.
                # B2/B3 use only the causal previous command; the future actual
                # jaw is still a valid measured target. B1 jaw holds previous.
                future_width=float(np.mean(np.asarray(future['qpos'])[jaw_indices]))
                if 'measured_gripper_width_m'in atom:
                    assert abs(future_width-atom['measured_gripper_width_m'])<1e-7
                delta=pose_delta(T,F);base_delta=fs[3:6]-state[3:6]
                label=np.r_[delta,base_delta,future_width-width,pose_delta(C,F)]
                b0=np.r_[np.zeros(10),pose_delta(C,T)]
                b1=np.r_[pose_delta(T,C),np.zeros(3),previous-width,np.zeros(6)]
                x=np.r_[current_pose,width,pose_delta(T,C),previous]
                assert x.shape==(14,)and extension.shape==(27,)and label.shape==(16,)
                records.append(dict(episode=ep['id'],scene=ep['scene_SHA256'],family=ep['family'],kind=ep['kind'],
                    horizon=horizon*2,x=x,extension=extension,y=label,B0=b0,B1=b1))
        support.append(dict(id=ep['id'],kind=ep['kind'],family=ep['family'],scene_SHA256=ep['scene_SHA256'],rows=len(records)-before))
        print('WME_TASK_EPISODE',ep['id'],len(records)-before,flush=True)
        assert time.monotonic()-begin<7200
    scenes=sorted({r['scene']for r in records});assert len(scenes)==14
    folds=[];errors={};family_errors={};kind_errors={};fit_count=0
    for horizon in [50,150,500]:
        rows=[r for r in records if r['horizon']==horizon]
        X=np.asarray([r['x']for r in rows]);E=np.asarray([r['extension']for r in rows]);Y=np.asarray([r['y']for r in rows]);G=np.asarray([r['scene']for r in rows])
        for held in scenes:
            train=G!=held;test=G==held
            if not train.any()or not test.any():continue
            B2=fit(X,Y,train,test);B3=fit(np.c_[X,E],Y,train,test);fit_count+=2
            predicted=dict(B0=np.asarray([r['B0']for r,t in zip(rows,test)if t]),B1=np.asarray([r['B1']for r,t in zip(rows,test)if t]),B2=B2,B3=B3)
            detail={}
            for name,p in predicted.items():
                e=Y[test]-p;detail[name]=metrics(e);errors.setdefault((horizon,name),[]).extend(e)
                for row,err in zip([r for r,t in zip(rows,test)if t],e):
                    family_errors.setdefault((horizon,row['family'],name),[]).append(err)
                    kind_errors.setdefault((horizon,row['kind'],name),[]).append(err)
            folds.append(dict(horizon_ms=horizon,held_scene_SHA256=held,train_rows=int(train.sum()),held_rows=int(test.sum()),metrics=detail))
    aggregate=[dict(horizon_ms=k[0],model=k[1],metrics=metrics(v))for k,v in sorted(errors.items())]
    family=[dict(horizon_ms=k[0],family=k[1],model=k[2],metrics=metrics(v))for k,v in sorted(family_errors.items())]
    kinds=[dict(horizon_ms=k[0],kind=k[1],model=k[2],metrics=metrics(v))for k,v in sorted(kind_errors.items())]
    a={r['model']:r['metrics']['TCP_position_RMSE_m']for r in aggregate if r['horizon_ms']==500}
    by_family={f:{r['model']:r['metrics']['TCP_position_RMSE_m']for r in family if r['horizon_ms']==500 and r['family']==f}for f in ['F1','F2']}
    benefit=1-a['B3']/a['B2'];guard={f:v['B3']/v['B2']-1 for f,v in by_family.items()}
    write(out/'PUBLIC_ACTUAL.json',dict(schema='V98_NIGHT_TASK_EXECUTOR_PREDICTION_ACTUAL',source=ref(Path(__file__)),
        prespec=ref(out/'PRESPEC_BEFORE_RESULTS.json'),episodes=support,used_episodes=len(support),used_scene_groups=len(scenes),
        rows=len(records),support_missing=dict(miss),feature_dimensions=dict(B2=14,B3=41),
        future_jaw_command_omitted_from_all_features_not_preexecution_proven=True,
        candidate_reference_proven_by_first_installed_wire_and_all10_ACK_knots=True,
        ACK_future_not_a_feature=True,no_future_base_commands=True,scene_folds=folds,
        aggregate=aggregate,by_family=family,by_Teacher_or_Student=kinds,
        primary_500ms_TCP_RMSE_relative_improvement=benefit,family_relative_degradation=guard,
        mechanism_gate_pass=bool(benefit>=.10 and max(guard.values())<=.10),
        actual_closed_form_fits=fit_count,CPU_wall_seconds=time.monotonic()-begin,CPU_affinity=sorted(__import__('os').sched_getaffinity(0)),
        peak_RSS_kB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        neural_updates=0,GPU_seconds=0,model_calls=0,physics_ticks=0,FK_calls=0,
        not_task_success_or_causal_Controller_state_benefit_or_independent_release=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);a=p.parse_args();globals()[a.mode](a.root)
