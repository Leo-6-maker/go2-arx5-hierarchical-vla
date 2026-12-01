"""Independent endpoint/negative checks and exact original exposed stage scorer."""
import argparse
import inspect
import json
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
import v911_motion as motion
from v911_study import Inputs,write,clean,statistics
from v911_native_cpu import NativeCase


def native(root):
    from scripts.pi0292.eval_contract import matrix10
    prior=root/'V911/BASELINE_AND_P0_02';study=root/'V911/LOCKED_STUDY_01'
    out=root/'V911/TERMINAL_NATIVE_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    db=Inputs(root);base=read(prior/'BASELINE.private.json')
    front=read(study/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json');witness=read(study/'FEASIBLE_TARGET_WITNESS_ACTUAL.json')
    write(out/'INTENT.json',dict(epoch=time.time(),scope='MEASUREMENT_ONLY_P10_END_AT_500MS_AND_FROZEN_JAW_REFUSALS',
        existing_method_SHA256=sha(prior/'METHOD_PRELOCK.json'),existing_frontier_SHA256=sha(study/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json'),
        original_methods_grids_targets_and_parameters_unchanged=True,new_model_calls=0,physics=0,
        endpoint_audit_not_new_independent_regression=True))
    checked=[];localization=[];pointwise=0
    keys=[int(x['id'][4:])if x['id'].startswith('ROW')else x['id']for x in front['rows']]
    for i in keys:
        key=db.key(i);b,n,ctx=db.values(i);case=NativeCase(ctx,n,out/key);baseline=base[key]
        if not baseline['original_pass']:continue
        B=case.compile(b);M=db.prediction(i,'M250');z=motion.residual(b,M,matrix10)
        f=next(x for x in front['rows']if x['id']==key);alpha=f['selected_alpha']
        value=motion.apply(b,z,alpha,matrix10);C=case.compile(value)
        delta=float(np.max(np.abs(np.asarray(C['P11_jaw_0_to_500ms_m'])-B['P11_jaw_0_to_500ms_m'])))
        checked.append(dict(id=key,population='M250_FRONTIER',delta_0_to_500ms_m=delta,
            jaw_preserved=delta<=motion.JAW_ATOL_M,bitwise=np.array_equal(C['P11_jaw_0_to_500ms_m'],B['P11_jaw_0_to_500ms_m'])))
        if isinstance(i,str)or i>=402:
            full=motion.apply(b,z,1,matrix10);trace=case.compile(full,trace=True)
            localization.append(dict(id=key,alpha=1.,raw_jaw_bitwise=np.array_equal(full[:,9],b[:,9]),original=clean(trace)))
    # A witness is valid only if the entire actual P10 (including its right
    # endpoint) preserves jaw. This does not select any new coefficients.
    for j,w in enumerate(witness['rows']):
        if w['selected_alpha']in(None,0):continue
        i=int(w['id'][4:]);b,n,ctx=db.values(i);case=NativeCase(ctx,n,out/f'WITNESS_{j:04d}');B=case.compile(b)
        mask=db.data['original_mask'][i];T=matrix10(b);z=np.zeros((40,6))
        for k in np.flatnonzero(mask):
            z[k,:3]=T[k,:3,:3].T@(db.data['target_position'][i,k]-T[k,:3,3])
            z[k,3:]=motion.log(T[k,:3,:3].T@db.data['target_rotation'][i,k])
        if w['selected_recipe']==1:
            C=np.asarray(B['P10_policy_intent'])
            for k in np.flatnonzero(mask&(np.arange(40)<10)):
                z[k,:3]=T[k,:3,:3].T@(db.data['target_position'][i,k]-C[k,:3,3])
                z[k,3:]=motion.log(C[k,:3,:3].T@db.data['target_rotation'][i,k])
        z=motion.fit(z,mask,w['representation']);v=motion.apply(b,z,w['selected_alpha'],matrix10);C=case.compile(v)
        delta=float(np.max(np.abs(np.asarray(C['P11_jaw_0_to_500ms_m'])-B['P11_jaw_0_to_500ms_m'])))
        checked.append(dict(id=w['id'],population='ORACLE_'+w['representation'],delta_0_to_500ms_m=delta,
            jaw_preserved=delta<=motion.JAW_ATOL_M,bitwise=np.array_equal(C['P11_jaw_0_to_500ms_m'],B['P11_jaw_0_to_500ms_m'])))
    # Required negative paths: a real missing ACK stays UNKNOWN; target NaNs
    # outside the real mask are neither fitted nor transformed into labels.
    unknown=db.catalog[0];b,n,ctx=db.values(0);case=NativeCase(ctx,n,out/'REAL_MISSING_ACK_NEGATIVE')
    missing=case.compile(b);assert missing['status']=='UNKNOWN'and case.counter==0
    synthetic=np.full((40,6),np.nan);mask=np.arange(40)<10;synthetic[mask]=0
    assert np.isfinite(motion.fit(synthetic,mask,'POINTWISE')).all()
    assert np.isfinite(motion.fit(synthetic,mask,'CUBIC8')).all()
    zero=motion.apply(b,np.ones((40,6)),0,matrix10);assert zero.tobytes()==b.tobytes()
    grid=[dict(alpha=a,original_pass=a in(.5,.125,0),jaw_isolated=True)for a in motion.ALPHAS]
    assert motion.select(grid)['alpha']==.5
    assert list(inspect.signature(motion.select).parameters)==['grid']
    allgood=all(x['jaw_preserved']for x in checked)
    write(out/'ACTUAL.json',dict(schema='V911_FULL_PHYSICAL_P10_JAW_ENDPOINT_AUDIT',rows=checked,
        all_pass=allgood,counts={p:sum(x['population']==p for x in checked)for p in sorted({x['population']for x in checked})},
        jaw_max_delta_m=max(x['delta_0_to_500ms_m']for x in checked),
        prior_10_interval_START_checks_extended_to_right_endpoint=True,
        actual_missing_ACK_UNKNOWN=True,zero_raw_byte_identity=True,unsupported_NaNs_not_fitted=True,
        selector_signature_has_no_target_or_score=True,nonmonotonic_grid_largest_pass_fixture=True,
        zero_new_model_calls=True,no_optimizer_or_physics=True))
    write(out/'FROZEN_JAW_MOTION_REJECTION_LOCALIZATION_ACTUAL.json',dict(rows=localization,n=len(localization),
        failures=sum(not x['original']['original_pass']for x in localization),no_new_model_or_physics=True))
    print('ENDPOINT_AUDIT',allgood,'max_delta',max(x['delta_0_to_500ms_m']for x in checked),flush=True)


def stages(root):
    from v92_diag_eval import score
    out=root/'V911/ORIGINAL_STAGE_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    db=Inputs(root);original=read(root/'V93/F7_B/HEAD_EVAL_01/STEP0250_ACTUAL.json');baseline={x['id']:x for x in original['rows']}
    frontier=read(root/'V911/LOCKED_STUDY_01/RESIDUAL_SCALE_FRONTIER_ACTUAL.json')
    selected={x['id']:x for x in frontier['rows']};jobs={}
    for folder in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        directory=root/folder;actors=read(directory/'ACTOR_MANIFEST.json')['packets'];contexts=read(directory/'SCORING_CONTEXT.private.json')['rows']
        for a,c in zip(actors,contexts,strict=True):
            assert a['id']==c['id'];p=directory/a['file'];assert sha(p)==a['sha256']
            jobs[a['id']]=(a,c,p)
    results=[]
    for i,row in enumerate(db.rows):
        if row['head_train']or row['origin']!='OLD'or row['actor_id']not in jobs:continue
        actor,context,path=jobs[row['actor_id']]
        key=db.key(i);s=selected[key];sp=root/f'V911/LOCKED_STUDY_01/SELECTED_{i:03d}.npz'
        if sp.exists():
            with np.load(sp)as f:value=f['physical_H40'].copy()
        else:value=db.values(i)[0]
        with np.load(path)as f:packet={k:f[k].copy()for k in f.files}
        metrics=score(value,packet,context,actor['previous_reference']);b=baseline[row['actor_id']]
        # Exact pre-existing original stage scorer, no new acceptance threshold.
        prior=b['original_metrics'];old=prior['original_envelope']['original_full_H40_pass'];new=metrics['original_envelope']['original_full_H40_pass']
        results.append(dict(row=i,id=row['actor_id'],family=row['family'],group=row['group'],phase=row['phase'],
            baseline_original_raw_H40_pass=old,selected_original_raw_H40_pass=new,new_raw_rejection=old and not new,
            baseline_original_G7_pass=not prior['jaw']['original_execution_speed_exceeded'],
            selected_original_G7_pass=not metrics['jaw']['original_execution_speed_exceeded'],
            baseline_p10_jaw_change_mm=prior['p10_candidate_jaw_change_mm'],selected_p10_jaw_change_mm=metrics['p10_candidate_jaw_change_mm'],
            baseline_p10_highest_z_mm=prior['p10_highest_z_mm'],selected_p10_highest_z_mm=metrics['p10_highest_z_mm'],
            selected_current_L1_status='UNKNOWN'if s['selected_alpha']is None else'PASS',
            original_metrics=metrics))
    assert len(results)==48
    write(out/'ACTUAL.json',dict(schema='V911_EXACT_ORIGINAL48_STAGE_SCORER_REGRESSION',rows=results,
        stage_counts={g:dict(n=sum(x['group']==g for x in results),
            baseline_raw_pass=sum(x['group']==g and x['baseline_original_raw_H40_pass']for x in results),
            selected_raw_pass=sum(x['group']==g and x['selected_original_raw_H40_pass']for x in results),
            newly_raw_rejected=sum(x['group']==g and x['new_raw_rejection']for x in results))for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']},
        original_scorer_path=inspect.getfile(score),original_scorer_SHA256=sha(Path(inspect.getfile(score))),
        original_baseline_preexisting_SHA256=sha(root/'V93/F7_B/HEAD_EVAL_01/STEP0250_ACTUAL.json'),
        original_source_match_pinned_commit_to_be_verified_at_publication=True,
        method_initial_scoring_index_path_was_null=True,
        no_scorer_or_threshold_changed=True,exposed_regression_not_blind=True,
        new_model_calls=0,optimizer_updates=0,physics_ticks=0))
    print('ORIGINAL_STAGE48_COMPLETE',sum(x['new_raw_rejection']for x in results),'new_raw_rejections',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['native','stages']);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    if a.mode=='native':
        import mujoco
        from go2arx5_vla.world_model.native_replay import forbid_integration
        with forbid_integration(mujoco)as effects:native(a.root);assert not effects
    else:stages(a.root)
