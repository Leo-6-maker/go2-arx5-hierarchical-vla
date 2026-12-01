"""Actual frozen-native CPU V9.13 studies; no model/optimizer/World invocation."""
import argparse
from collections import Counter
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import time
import numpy as np
from v97_f9_dataset_contract import read, sha, pinned
from v911_study import Inputs, statistics
from v911_native_cpu import NativeCase, pose7
import v911_motion as motion
import v913_motion as method


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False, default=lambda v: v.item() if isinstance(v, np.generic) else str(v))
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def ref(p): return dict(path=str(p), sha256=sha(p))


def envelope(B, context):
    from go2arx5_vla.world_model.mfree_query_diagnostics_v2 import analyze
    reference = np.asarray(context['accepted_reference_TCP']) if 'accepted_reference_TCP' in context else pose7(context['accepted_pose7'])
    return analyze(B, np.asarray(context['state_eef10']), np.asarray(context['policy_from_world']), reference)


def checked(case, B, z, alpha, base, ctx):
    from scripts.pi0292.eval_contract import matrix10
    try: value = motion.apply(B, z, alpha, matrix10)
    except ValueError as error:
        if str(error) not in ('MOTION_POSITION_SUPPORT_20MM', 'MOTION_ROTATION_SUPPORT_5DEG'): raise
        return None, dict(alpha=alpha, status='REJECT_SUPPORT', original_pass=False,
                          jaw_isolated=False, joint_pass=False, rejection=str(error))
    result = case.compile(value)
    result['alpha'] = alpha
    result['raw_envelope'] = envelope(value, ctx)
    result['raw_jaw_bitwise'] = bool(np.array_equal(value[:, 9], B[:, 9]))
    if result['original_pass'] and base['original_pass']:
        delta = float(np.abs(np.asarray(result['P11_jaw_0_to_500ms_m'])-base['P11_jaw_0_to_500ms_m']).max())
        result['jaw_isolated'] = delta <= motion.JAW_ATOL_M
        result['jaw_delta_m'] = delta
    else: result['jaw_isolated'] = False
    result['joint_pass'] = bool(result['original_pass'] and result['jaw_isolated'] and
                                result['raw_jaw_bitwise'] and result['raw_envelope']['original_full_H40_pass'])
    return value, result


def compact(r):
    return {k:v for k,v in r.items() if k not in ('P10_command','P10_policy_intent','P10_jaw_m','P11_jaw_0_to_500ms_m')}


def bind(root):
    import v4_long_watch, v92_diag_eval, scipy
    from go2arx5_vla.world_model import fusion_trajectory_adapter as limits
    from go2arx5_vla.world_model import mfree_query_diagnostics_v2 as diag
    out = root/'V913'; out.mkdir(mode=0o700, exist_ok=True)
    lock = read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json')
    b = read(root/'V912/PREPARED_01/CORE_BINDING.json')
    contract = method.contract()
    contract.update(scipy_version=scipy.__version__, actual_limits={k:getattr(limits,k) for k in dir(limits) if k.startswith('MAX_')},
                    original_binding=ref(root/'V912/PREPARED_01/CORE_BINDING.json'),
                    actual_sources={str(p):sha(p) for p in map(Path,[v4_long_watch.__file__,v92_diag_eval.__file__,limits.__file__,diag.__file__,__file__,method.__file__])})
    write(out/'CPU_METHOD_PRELOCK.json', contract)
    write(out/'NIGHT_AUTHORIZATION_AND_BINDING_ACTUAL.json', dict(schema='V913_ACTUAL_EXECUTOR_BINDING',
          T0_epoch=time.time(), plan_SHA=method.PLAN, owner=lock['owner'], actual_uid=os.getuid(),
          actual_host=socket.gethostname(), current_user_authorized_attachment='ac709df8-e0a7-4bdb-9b77-c62e8132d84b/pasted-text-1.txt',
          scope='V913 registered roles and conditional successors; original closed roles unchanged',
          plan_files={p.name:sha(p) for p in (out/'PLAN').iterdir() if p.is_file() and not p.name.endswith('.b64')},
          previous_dataset=b['dataset'], previous_visits=b['visits'], previous_masks_unchanged=True,
          original_WorldLock=lock['mobile_world_lock'], original_neural_owner_lock=lock['neural_owner_lock'],
          same_executor_owner_Journal=True, no_second_scheduler=True,
          new_formal_cap=9250, new_fixed_cap=10136, night_H200_reservation_pool_seconds=21600,
          max_formal_by_role={k:250 for k in ['M1','M2','M3','M5','M4','M6']}, new_fixed_by_role=432, diagnostic_fixed=512,
          prior_formal=3100, prior_fixed_START=3196, prior_fixed_COMPLETE=3192,
          original_A_reserved=70843, original_deadline_epoch=1796445712,
          CPU_contract=ref(out/'CPU_METHOD_PRELOCK.json'), actual_models=0, actual_optimizer_updates=0, actual_physics_ticks=0))
    print('V913_ACTUAL_BINDING_AND_MATRIX_PRESEALED', flush=True)


def p0(root):
    db=Inputs(root); out=root/'V913/P0_01'; out.mkdir(mode=0o700)
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json'); ctxs=read(pinned(b['contexts']))
    roster=read(pinned(b['evaluation_roster'])); byid={r['id']:r for r in roster['rows']}
    previous=read(root/'V912/EVAL_STEP0100/SCORE_V02_ACTUAL.json')
    failures=[r for r in previous['original48_stage'] if r['new_rejection']]
    assert len(failures)==14
    rows=[]
    for r in failures:
        ident=r['id']; ctx=ctxs[ident]
        with np.load(root/'V912/EVAL_STEP0100/NATIVE_CPU'/(ident+'.npz')) as f:
            value=f['selected'].copy(); B=f['base_B0'].copy()
        results={}
        for role, a in [('B0', B), ('R1_100', value)]:
            report=envelope(a,ctx); first=report['first_temporal_exceedance']; k=r['first_temporal_exceedance']['k']
            pos=a[:,:3]; velocity=np.diff(pos,axis=0)/.05
            padded=np.vstack((np.zeros(3),velocity,np.zeros(3)))
            acc=np.diff(padded,axis=0)/.05
            scalar=float(np.linalg.norm(acc[k]))
            original=float(report['paths']['nominal']['channels']['linear_acceleration']['peak_value'])
            assert np.isclose(np.linalg.norm(acc,axis=1).max(),original,atol=1e-9,rtol=1e-8)
            lo=max(k-1,0);hi=min(k+2,40)
            results[role]=dict(first=first, full_raw_pass=report['original_full_H40_pass'],
                position_indices=list(range(lo,hi)),position_policy_m=pos[lo:hi].tolist(),
                position_times_s=(np.arange(lo,hi)*.05).tolist(),
                incoming_velocity_m_s=padded[k].tolist(),outgoing_velocity_m_s=padded[k+1].tolist(),
                difference_over_dt_m_s2=acc[k].tolist(),observed_m_s2=scalar,threshold_m_s2=.25,
                padded_velocity_used=k in(0,39), original_geometry_peak_m_s2=original,
                original_saved_first_matches=first==r['first_temporal_exceedance'] if role=='R1_100' else None)
        delta=value[:,:3]-B[:,:3]
        rows.append(dict(id=ident,actor_id=r['actor_id'],family=r['family'],group=r['group'],
            original_failure=r['first_temporal_exceedance'],results=results,
            residual_adjacent_m=delta[max(k-1,0):min(k+2,40)].tolist(),
            original_P10_interval_start_s=(np.arange(10)*.05).tolist(),
            original_future_H40_times_s=(np.arange(40)*.05).tolist(),
            actual_two_ACK_ticks=[x['native_step']for x in ctx['two_boundaries']],
            actual_compiled_100=next(x for x in read(root/'V912/EVAL_STEP0100/NATIVE_CPU/ACTUAL.private.json')['rows'] if x['id']==ident)['selected'],
            context_status=ctx['context_status']))
    assert all(r['results']['R1_100']['original_saved_first_matches'] for r in rows)
    write(out/'ENDPOINT_SEMANTICS_ACTUAL.private.json',dict(rows=rows,first_indices=dict(Counter(r['original_failure']['k']for r in rows)),
          all14_internal_three_point_acceleration=True,none14_uses_zero_velocity_endpoint_padding=True,
          acceleration_k_formula='(p[k+1]-2*p[k]+p[k-1])/.05^2 at internal k; true endpoint rest only k0/k39',
          original_scorer_unchanged=True,physics_ticks=0,model_calls=0))
    print('V913_ORIGINAL_14_ACCELERATION_BOUNDARIES_REPRODUCED',flush=True)


def translation_projection(B, target, mask, local):
    from scipy.optimize import minimize
    from go2arx5_vla.world_model import fusion_trajectory_adapter as limits
    A=method.basis(True)[1] if local else np.eye(40)
    n=A.shape[1]; K=np.kron(A,np.eye(3)); base=B[:,:3]
    D=np.diff(np.eye(40),axis=0)/.05
    E=np.diff(np.vstack((np.zeros((1,40)),D,np.zeros((1,40)))),axis=0)/.05
    # SI norms, original zero-velocity start/end. Full original seam is checked
    # after solving, by NativeCase; the compiled feasible set is not called convex.
    def objective(x):
        q=(K@x).reshape(40,3); error=(base+q-target)[mask]
        return float(np.sum(error**2)+1e-8*np.sum(q*q))
    def gradient(x):
        q=(K@x).reshape(40,3); d=np.where(mask[:,None],base+q-target,0.)+1e-8*q
        return 2*K.T@d.reshape(-1)
    mats=[(np.kron(D,np.eye(3)),limits.MAX_TRANSLATION_SPEED_M_S),
          (np.kron(E,np.eye(3)),limits.MAX_TRANSLATION_ACCELERATION_M_S2),
          (np.eye(120),.020)]
    cons=[]
    for H, limit in mats:
        offset=H@base.reshape(-1) if H.shape[0]!=120 or limit!=.020 else np.zeros(120)
        J=(H@K).reshape(-1,3,3*n)
        def fun(x,J=J,offset=offset,limit=limit):
            y=np.einsum('ijk,k->ij',J,x)+offset.reshape(-1,3)
            return limit**2-np.sum(y*y,axis=1)
        def jac(x,J=J,offset=offset):
            y=np.einsum('ijk,k->ij',J,x)+offset.reshape(-1,3)
            return -2*np.einsum('ij,ijk->ik',y,J)
        cons.append(dict(type='ineq',fun=fun,jac=jac))
    zero=np.zeros(3*n)
    known_B0_margin=min(float(c['fun'](zero).min())for c in cons)
    if known_B0_margin < -1e-12: return None,dict(status='FAILED_B0_PROJECTION_CONSTRAINT',margin=known_B0_margin)
    solved=minimize(objective,zero,jac=gradient,constraints=cons,method='SLSQP',options=dict(maxiter=500,ftol=1e-9,disp=False))
    margin=min(float(c['fun'](solved.x).min())for c in cons)
    info=dict(success=bool(solved.success),solver_status=int(solved.status),message=str(solved.message),
              iterations=int(solved.nit),objective_m2=float(solved.fun),minimum_squared_margin=margin,known_B0_margin=known_B0_margin)
    if not solved.success or margin < -1e-9: return None,dict(status='FAILED',**info)
    return (K@solved.x).reshape(40,3),dict(status='SOLVED',**info)


def study(root, reuse_comparison=False):
    from scripts.pi0292.eval_contract import matrix10
    from go2arx5_vla.world_model import mfree_query_diagnostics_v2 as diag
    db=Inputs(root); out=root/('V913/CPU_WITNESS_03' if reuse_comparison else 'V913/CPU_STUDY_01');out.mkdir(mode=0o700)
    prelock=root/'V913/CPU_METHOD_PRELOCK.json';assert read(prelock)['plan_SHA']==method.PLAN
    write(out/'START.json',dict(epoch=time.time(),prelock=ref(prelock),source=ref(Path(__file__)),model_calls=0,physics_ticks=0))
    binding=read(root/'V912/PREPARED_01/CORE_BINDING.json'); contexts=read(pinned(binding['contexts']))
    roster=read(pinned(binding['evaluation_roster']))['rows']
    cached_baseline=read(root/'V911/BASELINE_AND_P0_02/BASELINE.private.json')
    compare=[]; witnesses=[]; W=[]; classes={k:[]for k in method.REPRESENTATIONS}; reconstruction={k:[]for k in method.REPRESENTATIONS}; abas=[]
    # First finite cached prediction comparison: only the fixed time operator
    # changes. Labels never enter this runtime alpha selector.
    if reuse_comparison:
        previous=root/'V913/CPU_STUDY_01/CACHED136_TIME_SUPPORT_ACTUAL.private.json'
        original_comparison=read(previous)
        assert len(original_comparison['rows'])==544 and original_comparison['selector_unchanged']
        write(out/'REUSED_COMPARISON_ACTUAL.json',dict(source=ref(previous),unchanged_basis=ref(prelock),
              only_repair='solver status field disambiguation', no_new_model_or_optimizer=True))
    for count,row in enumerate([] if reuse_comparison else roster):
        ident=row['id']; i=row['dataset_row'] if row['dataset_row'] is not None else ident
        B,n,ctx=db.values(i);ctx=copy.deepcopy(ctx)
        case=NativeCase(ctx,n,out/('COMPARE_'+ident));base=case.compile(B)
        with np.load(root/'V912/EVAL_STEP0100'/(ident+'.npz'))as f:value=f['physical_H40'].copy()
        z=motion.residual(B,value,matrix10)
        for rep in ('B0',)+method.REPRESENTATIONS:
            q=np.zeros_like(z)if rep=='B0'else method.project(z,rep); grid=[]
            for alpha in motion.ALPHAS:
                v,r=checked(case,B,q,alpha,base,ctx)
                if v is not None and r['original_pass']:r['compiled_score']=db.score(i,v,r)
                grid.append(r)
            selected=motion.select(grid)
            compare.append(dict(id=ident,scope=row['scope'],representation=rep,grid=[compact(x)for x in grid],
                selected_alpha=selected['alpha']if selected else None,selected_joint_pass=selected['joint_pass']if selected else None,
                baseline_score=db.score(i,B,base)if base['original_pass']else None,
                selected_score=selected.get('compiled_score')if selected else None))
        if count in (0,90,111):
            third=case.compile(B); independent=NativeCase(copy.deepcopy(ctx),n,out/('ABA_'+ident)).compile(B)
            ok=base.get('wire_SHA256')==third.get('wire_SHA256')==independent.get('wire_SHA256')
            assert ok;abas.append(dict(id=ident,ABA_and_independent_B0_wire_equal=ok))
        if count%20==0:print('V913_CACHED_REPRESENTATION',count,flush=True)
    if not reuse_comparison:
        write(out/'CACHED136_TIME_SUPPORT_ACTUAL.private.json',dict(rows=compare,ABA=abas,models=0,training=0,physics=0,selector_unchanged=True))
    new=[i for i,r in enumerate(db.rows)if r['head_train']and r['origin']=='D9'];assert len(new)==42
    for count,i in enumerate(new):
        ident=db.key(i); B,n,ctx=db.values(i);ctx=copy.deepcopy(ctx);case=NativeCase(ctx,n,out/('W_'+ident));base=case.compile(B)
        assert base['original_pass'] and envelope(B,ctx)['original_full_H40_pass']
        target=db.data['target_position'][i];targetR=db.data['target_rotation'][i];mask=db.data['original_mask'][i]&(np.arange(40)<10)
        T=matrix10(B);z=np.zeros((40,6));z2=z.copy();C=np.asarray(base['P10_policy_intent'])
        for k in np.flatnonzero(mask):
            z[k,:3]=T[k,:3,:3].T@(target[k]-T[k,:3,3]);z[k,3:]=motion.log(T[k,:3,:3].T@targetR[k])
            z2[k,:3]=T[k,:3,:3].T@(target[k]-C[k,:3,3]);z2[k,3:]=motion.log(C[k,:3,:3].T@targetR[k])
        candidates=[];values={};projection=[]
        for rep in method.REPRESENTATIONS:
            for recipe,raw in enumerate((z,z2)):
                q=method.fit(raw,mask,rep)
                for a in motion.ALPHAS[:-1]:
                    cid=f'{rep}_R{recipe}_A{a:g}';v,r=checked(case,B,q,a,base,ctx)
                    r.update(id=cid,representation=rep,recipe=recipe)
                    if v is not None:
                        values[cid]=v
                        if r['original_pass']:r['compiled_score']=db.score(i,v,r)
                    candidates.append(r)
        for local in (True,False):
            dq,info=translation_projection(B,target,mask,local);rep='LOCAL_PROJECTION'if local else'FREE_PROJECTION';projection.append(dict(representation=rep,**info))
            q=np.zeros((40,6))
            if dq is not None:q[:,:3]=np.einsum('kji,kj->ki',T[:,:3,:3],dq)
            for a in motion.ALPHAS[:-1]:
                cid=f'{rep}_A{a:g}'
                if dq is None:r=dict(id=cid,representation=rep,alpha=a,status='FAILED_SOLVER',joint_pass=False,original_pass=False)
                else:
                    v,r=checked(case,B,q,a,base,ctx);r.update(id=cid,representation=rep)
                    if v is not None:
                        values[cid]=v
                        if r['original_pass']:r['compiled_score']=db.score(i,v,r)
                candidates.append(r)
        v,r=checked(case,B,np.zeros((40,6)),0,base,ctx);r.update(id='ZZ_B0',representation='B0',compiled_score=db.score(i,B,base));values['ZZ_B0']=B
        candidates.append(r);assert len(candidates)==41
        passed=[r for r in candidates if r['joint_pass']]
        best=min(passed,key=lambda r:(r['compiled_score']['position_RMS_mm'],r['id']))
        chosen=values[best['id']];W.append(chosen)
        for rep in method.REPRESENTATIONS:
            q=method.project(motion.residual(B,chosen,matrix10),rep);vr,rr=checked(case,B,q,1.,base,ctx)
            score=db.score(i,vr,rr)if vr is not None and rr['joint_pass']else db.score(i,B,base)
            reconstruction[rep].append(dict(id=ident,episode=db.rows[i]['episode'],selected_score=score,baseline_score=db.score(i,B,base),
                selected_alpha=1. if vr is not None and rr['joint_pass'] else 0.,representation=rep,
                reconstruction_joint_pass=rr['joint_pass'],reconstruction_original=compact(rr)))
            in_class=[x for x in passed if x['representation'] in (rep,'B0')]
            if rep=='POINTWISE':in_class += [x for x in passed if x['representation']=='FREE_PROJECTION']
            if rep=='LOCAL_CUBIC8':in_class += [x for x in passed if x['representation']=='LOCAL_PROJECTION']
            cbest=min(in_class,key=lambda x:(x['compiled_score']['position_RMS_mm'],x['id']))
            classes[rep].append(dict(id=ident,episode=db.rows[i]['episode'],selected_score=cbest['compiled_score'],
                baseline_score=db.score(i,B,base),selected_alpha=cbest['alpha'],selected_id=cbest['id']))
        witnesses.append(dict(id=ident,dataset_row=i,episode=db.rows[i]['episode'],baseline_score=db.score(i,B,base),
            selected_score=best['compiled_score'],selected_alpha=best['alpha'],selected_id=best['id'],
            all41=[compact(x)for x in candidates],projection=projection,real_executed_label=False))
        write(out/(ident+'_CANDIDATES.private.json'),witnesses[-1])
        with(out/'W_STAR.private.npz.part').open('wb')as f:np.savez_compressed(f,rows=np.array(new[:count+1]),physical_H40=np.stack(W))
        print('V913_W_STAR',count+1,ident,best['id'],best['compiled_score']['position_RMS_mm'],flush=True)
    with(out/'W_STAR.private.npz').open('xb')as f:np.savez_compressed(f,rows=np.array(new),physical_H40=np.stack(W))
    summary={}
    for rep,rows in classes.items():
        episodes={e:statistics([r for r in rows if r['episode']==e])for e in sorted({r['episode']for r in rows})}
        total=statistics(rows);summary[rep]=dict(all42=total,episodes=episodes,
            training_class_eligible=bool(total['fractional_improvement']>=.05 and all(x['fractional_improvement']>0 for x in episodes.values())))
    prior=root/'V913/CPU_WITNESS_02/W_STAR.private.npz'
    if prior.exists():
        with np.load(prior)as f:assert np.array_equal(f['physical_H40'],np.stack(W))
    write(out/'W_STAR_AND_CLASSES_ACTUAL.private.json',dict(rows=witnesses,common_W_star=ref(out/'W_STAR.private.npz'),
        summary=statistics(witnesses),class_results=summary,class_best=classes,representation_reconstruction=reconstruction,
        identical_W_star_to_prior_summary_name_error=prior.exists(),
        all_42_420_denominator=True,finite_candidates=1722,new_executed_labels=0,models=0,optimizer_updates=0,physics_ticks=0))
    print('V913_CPU_CLASS_RESULTS',json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=['bind','p0','study','witness']);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:
        if a.phase=='witness':study(a.root,True)
        else:{'bind':bind,'p0':p0,'study':study}[a.phase](a.root)
        assert not effects


if __name__=='__main__':main()
