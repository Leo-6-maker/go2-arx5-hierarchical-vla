"""Correct omitted P10 right-endpoint isolation, without changing a candidate."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from v97_f9_dataset_contract import read,sha
from v911_study import Inputs,write,clean,statistics,attach_score,check_candidate
from v911_native_cpu import NativeCase
import v911_motion as motion


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    src=root/'V911/LOCKED_STUDY_01';audit=read(root/'V911/TERMINAL_NATIVE_CPU_01/ACTUAL.json')
    out=root/'V911/RIGHT_ENDPOINT_CORRECTION_01';assert not out.exists();out.mkdir(mode=0o700)
    db=Inputs(root);front=read(src/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json');w=read(src/'FEASIBLE_TARGET_WITNESS_ACTUAL.json')
    failures=[r for r in audit['rows']if not r['jaw_preserved']]
    assert {(x['id'],x['population'])for x in failures}=={('ROW_380','M250_FRONTIER'),('ROW_094','M250_FRONTIER'),('ROW_380','ORACLE_POINTWISE')}
    write(out/'INTENT.json',dict(epoch=time.time(),fixed_candidate_sets_and_targets=True,
        bug='Initial isolation omitted the right endpoint at 500ms; independent full-P10 check found three invalid selections',
        original_bad_selections_retained=True,only_failed_inputs_requalified=True,
        original_atol_1e12_and_all_original_physical_gates_unchanged=True,
        no_new_fitting_hyperparameter_or_scientific_factor=True,
        no_new_model_optimizer_or_physics=True,source_SHA256=sha(Path(__file__))))
    corrections=[]
    for i in [380,94]:
        key=db.key(i);b,n,ctx=db.values(i);case=NativeCase(ctx,n,out/key);B=case.compile(b);attach_score(db,i,b,B)
        M=db.prediction(i);z=motion.residual(b,M,matrix10);grid=[];values={}
        for alpha in motion.ALPHAS:
            value,r=check_candidate(case,b,z,alpha,B,matrix10)
            if value is not None:attach_score(db,i,value,r);values[alpha]=value
            grid.append(r)
        s=motion.select(grid);assert s is not None
        row=next(r for r in front['rows']if r['id']==key);old=row['selected_alpha']
        row.update(grid=[clean(r)for r in grid],selected_alpha=s['alpha'],selected_score=s['compiled_score'],
            compiled_motion_change_P10_max_m=float(np.linalg.norm(np.asarray(s['P10_command'])[:,:3]-np.asarray(B['P10_command'])[:,:3],axis=1).max()),
            P10_path_m=s['P10_path_0_to_500ms_m'],P10_net_m=s['P10_net_0_to_500ms_m'],source_advance_atoms=s['source_advance_atoms_at_500ms'])
        p=out/f'SELECTED_{i:03d}.npz'
        with p.open('xb')as f:np.savez_compressed(f,physical_H40=values[s['alpha']])
        corrections.append(dict(id=key,population='M250_FRONTIER',old_alpha=old,new_alpha=s['alpha']))
        if i==380:
            mask=db.data['original_mask'][i];T=matrix10(b);z=np.zeros((40,6))
            for k in np.flatnonzero(mask):
                z[k,:3]=T[k,:3,:3].T@(db.data['target_position'][i,k]-T[k,:3,3])
                z[k,3:]=motion.log(T[k,:3,:3].T@db.data['target_rotation'][i,k])
            z2=z.copy();C=np.asarray(B['P10_policy_intent'])
            for k in np.flatnonzero(mask&(np.arange(40)<10)):
                z2[k,:3]=T[k,:3,:3].T@(db.data['target_position'][i,k]-C[k,:3,3])
                z2[k,3:]=motion.log(C[k,:3,:3].T@db.data['target_rotation'][i,k])
            candidates=[];best=B;recipe_best=None;alpha_best=0.
            for recipe,raw in enumerate([z,z2]):
                fitted=motion.fit(raw,mask,'POINTWISE')
                for alpha in motion.ALPHAS[:-1]:
                    value,r=check_candidate(case,b,fitted,alpha,B,matrix10)
                    if value is not None:attach_score(db,i,value,r)
                    candidates.append(dict(recipe=recipe,**clean(r)))
                    if r['original_pass']and r['jaw_isolated']and r['compiled_score']['position_RMS_mm']<best['compiled_score']['position_RMS_mm']-1e-9:
                        best=r;recipe_best=recipe;alpha_best=alpha
            row=next(r for r in w['rows']if r['id']==key and r['representation']=='POINTWISE')
            old=row['selected_alpha'];row.update(selected_alpha=alpha_best,selected_recipe=recipe_best,
                selected_score=best['compiled_score'],candidate_grid=candidates)
            corrections.append(dict(id=key,population='ORACLE_POINTWISE',old_alpha=old,new_alpha=alpha_best))
    front['populations']={s:statistics([r for r in front['rows']if r['split']==s and not r['id'].startswith('G02')])for s in ['TRAIN','EXPOSED_REGRESSION']}
    for representation in ['POINTWISE','CUBIC8']:
        g=[r for r in w['rows']if r['representation']==representation]
        w['summaries'][representation]=dict(all_TRAIN=statistics(g),new_TRAIN=statistics([r for r in g if r['origin']=='D9']),
            old_TRAIN=statistics([r for r in g if r['origin']=='OLD']),
            per_new_episode={e:statistics([r for r in g if r['episode']==e])for e in sorted({r['episode']for r in g if r['origin']=='D9'})},
            per_phase={p:statistics([r for r in g if r['phase']==p])for p in sorted({r['phase']for r in g})})
    for a in [front,w]:a.update(right_endpoint_0_to_500ms_included=True,initial_omission_and_correction_disclosed=True)
    write(out/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json',front);write(out/'FEASIBLE_TARGET_WITNESS_ACTUAL.json',w)
    write(out/'ACTUAL.json',dict(schema='V911_FULL_P10_ISOLATION_TECHNICAL_CORRECTION',corrections=corrections,
        all_other_selected_candidates_passed_independent_11_point_audit=True,
        no_new_model_or_physical_calls=True,no_new_solve_recipe=True,
        original_two_regression_passes_are_not_independent_samples=True,
        final_frontier_SHA256=sha(out/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json'),
        final_witness_SHA256=sha(out/'FEASIBLE_TARGET_WITNESS_ACTUAL.json')))
    print('CORRECTED_P10_RIGHT_ENDPOINT',corrections,flush=True)
    print('FINAL_NEWTRAIN_POINTWISE',w['summaries']['POINTWISE']['new_TRAIN'],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]);from v97_d9_native_entry import entry
    entry().bind_native(read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(root);assert not effects
