"""V9.11 CPU baseline, fixed frontier, target witness, and exposed regression."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
import v911_motion as motion
from v911_native_cpu import NativeCase,g02_context


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def clean(v):return {k:x for k,x in v.items()if k not in ['P10_command','P10_policy_intent','P10_jaw_m','P11_jaw_0_to_500ms_m']}


class Inputs:
    def __init__(self,root):
        self.root=root;self.rows=read(root/'V910/F9_DATA_01/ROWS.json')
        self.catalog=read(root/'V911/INPUTS_01/CATALOG.private.json')
        self.anchors=read(root/'V911/INPUTS_01/G02.private.json')
        actual=read(root/'V911/CPU_HEAD_RECONSTRUCTION_01/ACTUAL.json');assert actual['component_COMPLETE']==324
        self.rebuilt={(x['role'],x['row']):x['output']for x in actual['outputs']}
        with np.load(root/'V910/F9_DATA_01/DATA.npz')as f:self.data={k:f[k].copy()for k in f.files}

    def key(self,i):return f'ROW_{i:03d}'if isinstance(i,int)else i

    def values(self,i):
        if isinstance(i,str):
            a=next(a for a in self.anchors if f'G02_{a["query"]:04d}'==i)
            with np.load(pinned(a['B0_source']))as f:b=f['physical_F7B_H40'].copy();n=f['normalized'].copy()
            return b,n,g02_context(self.root,a)
        c=self.catalog[i];source=c['B0']or self.rebuilt[('B0',i)]
        with np.load(pinned(source))as f:b=f['physical_H40'].copy()
        n=np.zeros((1,40,32),np.float32);n[0,:,:7]=self.data['x'][i,2048:2328].reshape(40,7)
        return b,n,read(pinned(c['context']))

    def prediction(self,i,role='M250'):
        if isinstance(i,str):
            a=next(a for a in self.anchors if f'G02_{a["query"]:04d}'==i);source=a['F9'][role]
        else:source=self.catalog[i]['F9'].get(role)or self.rebuilt.get((role,i))
        if source is None:return None
        with np.load(pinned(source))as f:return f['physical_H40'].copy()

    def score(self,i,value,compiled=None):
        from scripts.pi0292.eval_contract import matrix10
        if isinstance(i,str):return None
        mask=self.data['original_mask'][i,:10];target=self.data['target_position'][i,:10]
        pred=matrix10(value[:10])if compiled is None else np.asarray(compiled['P10_policy_intent'])
        sq=np.linalg.norm(pred[:,:3,3]-target,axis=1)**2
        angles=[np.linalg.norm(motion.log(a.T@b))for a,b in zip(self.data['target_rotation'][i,:10],pred[:,:3,:3])]
        return dict(points=int(mask.sum()),position_squared_norm_m2=sq[mask].tolist(),
            position_RMS_mm=float(1000*np.sqrt(np.mean(sq[mask]))),rotation_mean_deg=float(np.rad2deg(np.asarray(angles)[mask]).mean()),
            physical_time='ACTUAL_INTERVAL_START_0_TO_450MS'if compiled is not None else'RAW_NOMINAL_0_TO_450MS')


def attach_score(db,i,value,result):
    result['raw_score']=db.score(i,value)
    result['compiled_score']=db.score(i,value,result)if result['original_pass']else None


def baseline(root):
    from scripts.pi0292.eval_contract import matrix10
    from go2arx5_vla.world_model import fusion_trajectory_adapter as e
    out=root/('V911/BASELINE_AND_P0_'+os.environ.get('V911_ATTEMPT','02'));assert not out.exists();out.mkdir(mode=0o700)
    db=Inputs(root);contract=motion.contract()
    contract.update(epoch=time.time(),plan_SHA='a24e65f09805862b2e2c25700cc660563f6a50e9',
        sources={p.name:sha(p)for p in Path(__file__).parent.glob('v911*.py')},
        baseline_index_sha256=sha(root/'V911/INPUTS_01/CATALOG.private.json'),
        original_baseline_vector_SHA256=sha(root/'V93/F7_B/HEAD_EVAL_01/STEP0250_ACTUAL.json'),
        original_scoring_source_SHA256=sha(root/'CODE/v92_diag_eval.py')if(root/'CODE/v92_diag_eval.py').exists()else None,
        original_limits=dict(translation_m_s=e.MAX_TRANSLATION_SPEED_M_S,rotation_rad_s=e.MAX_ANGULAR_SPEED_RAD_S,
            jaw_m_s=e.MAX_FINGER_SPEED_M_S,translation_m_s2=e.MAX_TRANSLATION_ACCELERATION_M_S2,rotation_rad_s2=e.MAX_ANGULAR_ACCELERATION_RAD_S2),
        current_original_L1_applied_to_old_Teacher_states_as_CPU_counterfactual=True,
        absent_normalized_padding25_ABI_zero_not_original_tensor_identity=True,
        inactive25_not_used_after_finite_shape_check=True)
    write(out/'METHOD_PRELOCK.json',contract)
    selected=list(range(414))+[f'G02_{a["query"]:04d}'for a in db.anchors]
    baselines={};identity=[];cases={}
    for count,i in enumerate(selected):
        key=db.key(i);b,n,ctx=db.values(i);case=NativeCase(ctx,n,out/key);cases[key]=case
        r=case.compile(b,trace=True);attach_score(db,i,b,r);baselines[key]=r
        if r['original_pass']:
            zero=motion.apply(b,np.ones((40,6)),0,matrix10);again=case.compile(zero)
            identity.append(dict(id=key,raw_bitwise=bool(np.array_equal(b,zero)),
                wire_bitwise=r['wire_SHA256']==again.get('wire_SHA256'),
                compiled_P10_bitwise=bool(np.array_equal(r['P10_command'],again.get('P10_command')))))
        if count%50==0:print('BASELINE',count,flush=True)
    write(out/'BASELINE.private.json',baselines)
    write(out/'BASELINE_VECTOR_PRESEALED.json',dict(epoch=time.time(),method_SHA256=sha(out/'METHOD_PRELOCK.json'),
        original_preexisting_F7B_vector_SHA256=contract['original_baseline_vector_SHA256'],
        current_original_L1_vector={k:dict(status=v['status'],reason=v.get('rejection'),
            raw_score=v['raw_score'],compiled_score=v['compiled_score'])for k,v in baselines.items()},
        before_nonzero_candidate_selection=True))
    write(out/'ZERO_IDENTITY_ACTUAL.json',dict(cases=len(identity),rows=identity,
        all_pass=all(r['raw_bitwise']and r['wire_bitwise']and r['compiled_P10_bitwise']for r in identity),
        original_invalid_or_unknown_not_repaired=dict(Counter(r['status']for r in baselines.values()))))
    localized=[]
    for count,i in enumerate(selected):
        key=db.key(i);b,n,ctx=db.values(i);case=cases[key]
        roles=list(db.catalog[i]['F9'])if isinstance(i,int)else['J100','J250','M100','M250']
        # Extra M250 TRAIN reconstructions are reserved for the locked study.
        for role in roles:
            value=db.prediction(i,role);r=case.compile(value,trace=True);raw=case.raw_report(value)
            localized.append(dict(id=key,role=role,raw=raw,original=clean(r),
                temporal_classification='RAW_H40_INDEX_0_TO9_P10_10_TO39_SUFFIX; RETIMED_WINDOWS_IDENTIFIED_SEPARATELY',
                original_knot_padding='RAW40_NO_ADDED_PADDING; ROLLING_SUFFIX_REPEATS_END_KNOT_BY_ORIGINAL_INTERFACE',
                xyz_workspace_limit='NO_XYZ_WORKSPACE_LIMIT_IN_THIS_FINITE_RAW_JAW_PREDICATE'))
        if count%50==0:print('P0',count,flush=True)
    write(out/'REFERENCE_REJECTION_LOCALIZATION_ACTUAL.json',dict(schema='V911_ORIGINAL_REFUSAL_LOCALIZATION',
        rows=localized,n=len(localized),baseline_counts=dict(Counter(v['status']for v in baselines.values())),
        zero_identity=sha(out/'ZERO_IDENTITY_ACTUAL.json'),models=0,physics=0,optimizer=0,
        live_consumption_or_task_success=False))
    print('BASELINE_P0_COMPLETE',len(localized),dict(Counter(v['status']for v in baselines.values())),flush=True)


def check_candidate(case,b,z,alpha,baseline,matrix10):
    try:
        value=motion.apply(b,z,alpha,matrix10);r=case.compile(value)
    except ValueError as error:
        value=None;r=dict(status='REJECT',original_pass=False,rejection=str(error))
    r['alpha']=alpha
    if r['original_pass']and baseline['original_pass']:
        delta=np.max(np.abs(np.asarray(r['P11_jaw_0_to_500ms_m'])-baseline['P11_jaw_0_to_500ms_m']))
        r['jaw_isolated']=bool(delta<=motion.JAW_ATOL_M)
        r['compiled_jaw_bitwise']=bool(np.array_equal(r['P11_jaw_0_to_500ms_m'],baseline['P11_jaw_0_to_500ms_m']))
        r['compiled_jaw_max_delta_m']=float(delta)
    else:r['jaw_isolated']=False
    r['raw_jaw_bitwise']=value is not None and np.array_equal(value[:,9],b[:,9])
    return value,r


def statistics(rows):
    squares=[];b_squares=[]
    for r in rows:
        if r.get('selected_score')is not None:
            squares+=r['selected_score']['position_squared_norm_m2'];b_squares+=r['baseline_score']['position_squared_norm_m2']
    a=1000*np.sqrt(np.mean(squares))if squares else None;b=1000*np.sqrt(np.mean(b_squares))if b_squares else None
    return dict(population=len(rows),complete_scored_rows=sum(r.get('selected_score')is not None for r in rows),
        unknown_or_baseline_invalid=sum(r.get('selected_score')is None for r in rows),scored_points=len(squares),
        selected_RMS_mm=float(a)if a is not None else None,baseline_RMS_mm=float(b)if b is not None else None,
        fractional_improvement=float(1-a/b)if b is not None and b>0 else None,
        alpha_distribution=dict(Counter(str(r.get('selected_alpha'))for r in rows)),
        fallback_included=True,nonzero=sum(r.get('selected_alpha',0)is not None and r.get('selected_alpha',0)>0 for r in rows))


def study(root):
    from scripts.pi0292.eval_contract import matrix10
    db=Inputs(root);prior=root/('V911/BASELINE_AND_P0_'+os.environ.get('V911_ATTEMPT','02'));baseline=read(prior/'BASELINE.private.json')
    assert read(prior/'ZERO_IDENTITY_ACTUAL.json')['all_pass']
    assert read(prior/'BASELINE_VECTOR_PRESEALED.json')['before_nonzero_candidate_selection']
    out=root/'V911/LOCKED_STUDY_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(epoch=time.time(),method_SHA256=sha(prior/'METHOD_PRELOCK.json'),
        baseline_SHA256=sha(prior/'BASELINE.private.json'),source_SHA256=sha(Path(__file__)),
        frozen_method_before_any_nonzero_scoring=True,regression_run_once_after_TRAIN_witness=True,
        formal_training=0,new_physical_cards=0))
    train=[i for i,r in enumerate(db.rows)if r['head_train']]
    newtrain=[i for i in train if i>=360];regress=[i for i,r in enumerate(db.rows)if not r['head_train']]
    g02=[f'G02_{a["query"]:04d}'for a in db.anchors]
    frontier=[];witness=[];retention=[]
    # Every setting above was locked before this first nonzero output. No
    # heldout labels or scores change it, including the finite oracle search.
    for count,i in enumerate(train+g02+regress):
        key=db.key(i);b,n,ctx=db.values(i);case=NativeCase(ctx,n,out/key);base=baseline[key]
        predicted=db.prediction(i,'M250')
        if predicted is not None:
            z=motion.residual(b,predicted,matrix10);grid=[];raw_values={}
            for alpha in motion.ALPHAS:
                value,r=check_candidate(case,b,z,alpha,base,matrix10)
                if value is not None:
                    attach_score(db,i,value,r);raw_values[alpha]=value
                grid.append(r)
            selected=motion.select(grid)
            item=dict(id=key,split='TRAIN'if isinstance(i,str)or db.rows[i]['head_train']else'EXPOSED_REGRESSION',
                grid=[clean(r)for r in grid],selected_alpha=selected['alpha']if selected else None,
                baseline_status=base['status'],baseline_score=base['compiled_score'],
                selected_score=selected.get('compiled_score')if selected else None,
                intended_translation_max_m=float(np.linalg.norm(z[:,:3],axis=1).max()),
                intended_rotation_max_rad=float(np.linalg.norm(z[:,3:],axis=1).max()))
            if selected:
                item.update(compiled_motion_change_P10_max_m=float(np.linalg.norm(np.asarray(selected['P10_command'])[:,:3]-np.asarray(base['P10_command'])[:,:3],axis=1).max()),
                    P10_path_m=selected['P10_path_0_to_500ms_m'],P10_net_m=selected['P10_net_0_to_500ms_m'],
                    source_advance_atoms=selected['source_advance_atoms_at_500ms'],
                    raw_selected_motion_SHA256=hashlib.sha256(raw_values[selected['alpha']][:,:9].tobytes()).hexdigest())
                if isinstance(i,int)and not db.rows[i]['head_train']:
                    p=out/f'SELECTED_{i:03d}.npz'
                    with p.open('xb')as f:np.savez_compressed(f,physical_H40=raw_values[selected['alpha']])
            frontier.append(item)
        # Oracle witness uses TRAIN only. Never construct target candidates for
        # G02 or any of the 90 exposed regression inputs.
        if isinstance(i,int)and db.rows[i]['head_train']:
            target=db.data['target_position'][i];targetR=db.data['target_rotation'][i];mask=db.data['original_mask'][i]
            B=matrix10(b);z=np.zeros((40,6))
            for k in np.flatnonzero(mask):
                z[k,:3]=B[k,:3,:3].T@(target[k]-B[k,:3,3])
                z[k,3:]=motion.log(B[k,:3,:3].T@targetR[k])
            mask10=mask&(np.arange(40)<10)
            # Second fixed recipe compensates the baseline's measured compiled
            # timing error once; it is an oracle diagnostic, never a policy.
            z2=z.copy()
            if base['original_pass']:
                C=np.asarray(base['P10_policy_intent'])
                for k in np.flatnonzero(mask10):
                    z2[k,:3]=B[k,:3,:3].T@(target[k]-C[k,:3,3])
                    z2[k,3:]=motion.log(C[k,:3,:3].T@targetR[k])
            for representation in ['POINTWISE','CUBIC8']:
                candidates=[];best=base;best_alpha=0.;best_recipe=None;best_value=b
                bestscore=base['compiled_score']
                for recipe,rawz in enumerate([z,z2]):
                    fitted=motion.fit(rawz,mask,representation)
                    for alpha in motion.ALPHAS[:-1]:
                        value,r=check_candidate(case,b,fitted,alpha,base,matrix10)
                        if value is not None:attach_score(db,i,value,r)
                        candidates.append(dict(recipe=recipe,**clean(r)))
                        if r['original_pass']and r['jaw_isolated']and bestscore is not None:
                            score=r['compiled_score']
                            if score['position_RMS_mm']<bestscore['position_RMS_mm']-1e-9:
                                best=r;bestscore=score;best_alpha=alpha;best_recipe=recipe;best_value=value
                witness.append(dict(id=key,episode=db.rows[i]['episode'],origin=db.rows[i]['origin'],phase=db.rows[i]['phase'],
                    representation=representation,baseline_status=base['status'],baseline_score=base['compiled_score'],
                    selected_score=bestscore,selected_alpha=best_alpha if bestscore is not None else None,
                    selected_recipe=best_recipe,finite_candidates=10,linear_fits=2 if representation=='CUBIC8'else 0,
                    raw_target_residual_exceeds_20mm=int(np.sum(np.linalg.norm(z[:,:3],axis=1)>motion.POSITION_BOUND)),
                    raw_target_residual_exceeds_5deg=int(np.sum(np.linalg.norm(z[:,3:],axis=1)>motion.ROTATION_BOUND)),
                    actual_supported_points=int(mask.sum()),candidate_grid=candidates,
                    finite_search_failure_not_empty_feasible_set=True,
                    new_Teacher_execution_label=False,not_a_deployable_policy=True))
        if count%20==0:print('LOCKED_CPU_STUDY',count,'of',len(train+g02+regress),flush=True)
        # Incremental private progress permits read-only diagnosis while this
        # bounded CPU task runs; no scheduler or scientific quota is created.
        with(out/'PROGRESS.private.json').open('w')as f:json.dump(dict(done=count+1,total=418,epoch=time.time()),f)
    write(out/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json',dict(schema='V911_FIXED_SIX_SCALE_FRONTIER',rows=frontier,
        populations={split:statistics([r for r in frontier if r['split']==split and not r['id'].startswith('G02')])for split in ['TRAIN','EXPOSED_REGRESSION']},
        no_label_selector=True,all_six_scales_actually_checked=True,original_baseline_invalid_preserved=True,
        additional_model_calls=0,optimizer_updates=0,physics_ticks=0))
    summaries={}
    for representation in ['POINTWISE','CUBIC8']:
        group=[r for r in witness if r['representation']==representation]
        summaries[representation]=dict(all_TRAIN=statistics(group),new_TRAIN=statistics([r for r in group if r['origin']=='D9']),
            old_TRAIN=statistics([r for r in group if r['origin']=='OLD']),
            per_new_episode={e:statistics([r for r in group if r['episode']==e])for e in sorted({r['episode']for r in group if r['origin']=='D9'})},
            per_phase={p:statistics([r for r in group if r['phase']==p])for p in sorted({r['phase']for r in group})})
    write(out/'FEASIBLE_TARGET_WITNESS_ACTUAL.json',dict(schema='V911_FINITE_TARGET_CONDITIONED_CPU_WITNESS',
        rows=witness,summaries=summaries,bounded_per_state_fits=True,no_global_optimum_or_WBC_impossibility_claim=True,
        model_calls=0,model_optimizer_updates=0,physics_ticks=0))
    for r in frontier:
        if r['split']=='EXPOSED_REGRESSION':
            base=baseline[r['id']]
            selected=next((g for g in r['grid']if g['alpha']==r['selected_alpha']),None)
            retention.append(dict(id=r['id'],baseline_status=base['status'],selected_alpha=r['selected_alpha'],
                selected_status=selected['status']if selected else'NO_VALID_BASELINE_OR_CANDIDATE',
                newly_rejected=base['original_pass']and selected is None,
                jaw_isolated=selected['jaw_isolated']if selected else None,
                original_unknown_or_rejected_preserved=not base['original_pass'],
                new_blind_evaluation=False))
    write(out/'CAPABILITY_RETENTION_REGRESSION_ACTUAL.json',dict(schema='V911_EXPOSED_REGRESSION_ONCE_FROZEN_METHOD',
        rows=retention,old78=78,G01=12,no_new_L1_rejection=not any(r['newly_rejected']for r in retention),
        F1_original_stage_score='SEPARATE_ORIGINAL_SCORER_POSTPROCESS_REQUIRED',fresh_blind=False,
        no_regression_label_fit=True,no_task_success_claim=True))
    print('LOCKED_STUDY_COMPLETE',json.dumps(summaries),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['baseline','study']);args=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(args.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:
        (baseline if args.mode=='baseline'else study)(args.root)
        assert not effects


if __name__=='__main__':main()
