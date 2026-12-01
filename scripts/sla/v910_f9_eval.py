"""Core independent restoration and locked original78 + correction-heldout P10."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned

def output(root):return root/('V910/F9_EVAL_'+os.environ.get('V910_EVAL_ATTEMPT','01'))


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def append(p,v):
    with p.open('a')as f:f.write(json.dumps(dict(epoch=time.time(),**v))+'\n');f.flush()


def predict(root):
    import jax
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='cpu'
    from v97_f9_pair_train import restore
    from v97_pose_math import head_logits
    from v96_f9_full_action_cpu import decode
    states=root/'V910/F9_STATES_01';proof=read(states/'FORMAL_TERMINAL_ACTUAL.json')
    assert proof['formal_updates']==500 and proof['engineering_updates']==4 and proof['all_finite']
    for name,d in proof['members'].items():assert sha(states/name)==d
    bind=sha(states/'HOPPER_BINDING.json');data=root/'V910/F9_DATA_01'
    with np.load(data/'DATA.npz',allow_pickle=False)as f:arrays={k:f[k].copy()for k in f.files}
    rows=read(data/'ROWS.json')
    with np.load(root/'F6/CACHE_02/CACHE.npz',allow_pickle=False)as f:base=[f['base'].copy()]
    for i in range(1,4):
        p=root/f'V910/F9_CACHE_0{i}/CACHE.npz';a=read(p.parent/'ACTUAL.json');assert sha(p)==a['cache']['sha256']
        with np.load(p,allow_pickle=False)as f:base.append(f['base'].copy())
    base=np.concatenate(base);assert len(base)==len(rows)
    selected=[i for i,r in enumerate(rows)if not r['head_train']]
    assert len(selected)==90 and sum(rows[i]['origin']=='OLD'for i in selected)==78
    prior=root/'V93/F7_B/HEAD_EVAL_01/STEP0250_ACTUAL.json'
    assert prior.stat().st_mtime<1796125816 # Already-sealed pre-training baseline, no post-hoc selection.
    original=read(prior);assert len(original['rows'])==78
    out=output(root);assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(roles=['J','M'],steps=[100,250],indices=selected,
        old78=78,correction_heldout12=12,head_calls_max=360,
        preexisting_baseline_file=dict(path=str(prior),sha256=sha(prior),mtime=prior.stat().st_mtime),
        baseline_vector_source='ORIGINAL78_PREEXISTING_F7B_EVALUATION_INCLUDING_FROZEN_CONTROL_ZERO_METRICS',
        baseline_new_index_created_after_training_but_no_new_baseline_values_or_thresholds_selected=True,
        no_new_SLA_forward_or_optimizer_or_physics=True,source_SHA256=sha(Path(__file__))))
    restored=[]
    for role in ['J','M']:
        (zero,_),step=restore(states/role/'STEP0000',bind,role,'FORMAL');assert step==0
        assert np.count_nonzero(np.asarray(zero['w3']))==np.count_nonzero(np.asarray(zero['b3']))==0
        for step in [100,250]:
            (p,adam),actual=restore(states/role/f'STEP{step:04d}',bind,role,'FORMAL');assert actual==step
            restored.append(dict(role=role,step=step,complete_SHA256=sha(states/role/f'STEP{step:04d}'/'COMPLETE.json'),full_head_and_Adam=True))
            for i in selected:
                append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='F9_HEAD',role=role,step=step,row=i))
                logits=np.array(head_logits(p,arrays['x'][i:i+1]),copy=True)[0]
                assert logits.shape==(40,7)and np.isfinite(logits).all()
                if role=='J':logits[:,:6]=0
                value=decode(base[i],logits)
                # Disabled motion uses the original nine raw channels, avoiding
                # a redundant SO(3) normalization roundoff in the CPU prototype.
                if role=='J':value[:,:9]=base[i,:,:9]
                if role=='J':assert np.array_equal(value[:,:9],base[i,:,:9])
                path=out/f'{role}{step:04d}_{i:03d}.npz'
                with path.open('xb')as f:np.savez_compressed(f,physical_H40=value,logits=logits)
                append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='F9_HEAD',role=role,step=step,row=i,output_SHA256=sha(path)))
    events=[json.loads(l)for l in(out/'COMPONENT_CALLS.jsonl').open()]
    assert sum(e['kind']=='START'for e in events)==sum(e['kind']=='COMPLETE'for e in events)==360
    write(out/'PREDICTION_ACTUAL.json',dict(head_START=360,head_COMPLETE=360,restored=restored,
        immutable_predictions_before_scoring=True,full_zero100250_Core_restoration=True,
        SLA_calls=0,physics_ticks=0,optimizer_updates=0))
    print('V910_F9_CORE_RESTORE_AND_FIXED360_PREDICTIONS_COMPLETE',flush=True)


def score(root):
    from scipy.spatial.transform import Rotation
    from scripts.pi0292.eval_contract import matrix10
    from v92_diag_eval import score as original_score
    from go2arx5_vla.sla_adapter.dense_g7_v6 import label_margin_report
    out=output(root);assert read(out/'PREDICTION_ACTUAL.json')['head_COMPLETE']==360
    data=root/'V910/F9_DATA_01';rows=read(data/'ROWS.json')
    with np.load(data/'DATA.npz',allow_pickle=False)as f:a={k:f[k].copy()for k in f.files}
    old={}
    for name in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        folder=root/name;actors=read(folder/'ACTOR_MANIFEST.json')['packets'];contexts=read(folder/'SCORING_CONTEXT.private.json')['rows']
        for actor,c in zip(actors,contexts,strict=True):
            p=folder/actor['file'];assert sha(p)==actor['sha256']
            with np.load(p,allow_pickle=False)as f:values={k:f[k].copy()for k in f.files}
            old[actor['id']]=(actor,c,values)
    previous=read(root/'V93/F7_B/HEAD_EVAL_01/STEP0250_ACTUAL.json');prior={r['id']:r for r in previous['rows']}
    summaries={};details={}
    selected=read(out/'INTENT.json')['indices']
    for role in ['J','M']:
        for step in [100,250]:
            evaluated=[]
            for i in selected:
                row=rows[i]
                with np.load(out/f'{role}{step:04d}_{i:03d}.npz',allow_pickle=False)as f:value=f['physical_H40']
                T=np.stack([matrix10(v)for v in value]);mask=a['original_mask'][i]& (np.arange(40)<10)
                e=T[:,:3,3]-a['target_position'][i];angles=Rotation.from_matrix(np.swapaxes(a['target_rotation'][i],-1,-2)@T[:,:3,:3]).magnitude()
                width=.002+.040*value[:,9];target=a['target_width'][i]
                try:grip=label_margin_report(value,dict(width_m=float(a['previous'][i]),source_native_s=0.,query_native_s=.05))
                except ValueError as error:
                    grip=dict(original_execution_speed_exceeded=None,original_label_rejected=True,rejection=str(error))
                item=dict(row=i,origin=row['origin'],episode=row['episode'],family=row['family'],group=row.get('group'),
                    P10_original_supported_points=int(mask.sum()),P10_position_squared_norm_m2=e[mask].__pow__(2).sum(axis=1).tolist(),
                    P10_rotation_deg=float(np.rad2deg(angles[mask]).mean()),P10_jaw_MAE_mm=float(1000*abs(width[mask]-target[mask]).mean()),
                    P10_jaw_progress_mm=float(1000*(width[9]-a['previous'][i])),
                    P10_teacher_jaw_progress_mm=float(1000*(target[9]-a['previous'][i])),
                    working_stroke=bool(np.all((width>=.002)&(width<=.042))),
                    full_H40_G7=grip)
                if row['origin']=='OLD'and row['actor_id']in old:
                    actor,context,packet=old[row['actor_id']]
                    try:
                        metrics=original_score(value,packet,context,actor['previous_reference'])
                        item['original_full_H40_pass']=metrics['original_envelope']['original_full_H40_pass']
                        item['original_metrics']=metrics
                    except (ValueError,RuntimeError)as error:
                        item['original_full_H40_pass']=False;item['original_rejection']=str(error)
                    p=prior[row['actor_id']]
                    item['baseline_Control_full_H40_pass']=p['zero_original_metrics']['original_envelope']['original_full_H40_pass']
                    item['baseline_F7B_full_H40_pass']=p['original_metrics']['original_envelope']['original_full_H40_pass']
                    item['baseline_F7B_P10_progress_mm']=p['P10_change_mm']
                    item['actor_id']=row['actor_id']
                evaluated.append(item)
            correction=[v for v in evaluated if v['origin']=='D9']
            squares=[x for v in correction for x in v['P10_position_squared_norm_m2']]
            F1=[v for v in evaluated if v['origin']=='OLD'and v['family']=='F1'and v['group']in ['APPROACH_DESCEND','LIFT','HOLD']and 'original_full_H40_pass'in v]
            close=[v for v in evaluated if v['origin']=='OLD'and v['family']=='F1'and v['group']=='CLOSE'and 'baseline_F7B_P10_progress_mm'in v]
            regression=[v['actor_id']for v in F1 if (v['baseline_Control_full_H40_pass']or v['baseline_F7B_full_H40_pass'])and not v['original_full_H40_pass']]
            summary=dict(role=role,step=step,old78=78,correction_heldout12=len(correction),
                heldout_P10_position_RMS_mm=float(1000*np.sqrt(np.mean(squares))),
                heldout_P10_jaw_MAE_mm=float(np.mean([v['P10_jaw_MAE_mm']for v in correction])),
                heldout_rotation_mean_deg=float(np.mean([v['P10_rotation_deg']for v in correction])),
                F1_necessary_motion_regression_ids=regression,
                F1_CLOSE_positive_direction_preserved=all(v['P10_jaw_progress_mm']*v['P10_teacher_jaw_progress_mm']>0
                    for v in close if v['baseline_F7B_P10_progress_mm']*v['P10_teacher_jaw_progress_mm']>0),
                working_stroke_pass=sum(v['working_stroke']for v in evaluated),
                full_G40_speed_pass=sum(v['full_H40_G7']['original_execution_speed_exceeded']is False for v in evaluated),
                original48_full_H40_pass=sum(v['original_full_H40_pass']for v in evaluated if 'original_full_H40_pass'in v))
            summaries[f'{role}{step}']=summary;details[f'{role}{step}']=evaluated
    j=summaries['J250'];m=summaries['M250'];base=j['heldout_P10_position_RMS_mm']
    gates=dict(heldout_position_atleast25pct=base>0 and m['heldout_P10_position_RMS_mm']<=.75*base,
        F1_original_necessary_pass_vector_retained=not m['F1_necessary_motion_regression_ids'],
        F1_CLOSE_P10_progress_retained=m['F1_CLOSE_positive_direction_preserved'])
    # A negative necessary gate closes native admission. Missing later geometry,
    # full L1 and genuine end-to-end qualification cannot be promoted to PASS.
    result=dict(schema='V910_F9_FIXED_MATCHED_OFFLINE_RESULT',summaries=summaries,necessary_gates=gates,
        any_necessary_failed=not all(gates.values()),natural_cards_admitted=False,
        original_full_L1_context_and_G02_risk_and_live_end_to_end='PENDING_SEPARATE_ORIGINAL_QUALIFICATION_NOT_WAIVED',
        position_RMS_definition='sqrt(mean(||p_pred-p_actual_teacher_interval_start||^2)) over ALL heldout real valid P10 points, never common-fit subset',
        fixed_head_component_START=360,fixed_head_component_COMPLETE=360,model_SLA_calls=0,physics_ticks=0,optimizer_updates=0,
        one_seed_one_correction_heldout_episode_pilot=True,source_SHA256=sha(Path(__file__)))
    write(out/'SCORED_ROWS.private.json',details);write(out/'ACTUAL.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['predict','score']);p.add_argument('root',type=Path);a=p.parse_args();(predict if a.mode=='predict'else score)(a.root)
