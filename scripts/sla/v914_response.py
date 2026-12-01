"""Registered P0/P6 matched scene-CV Ridge response; existing TRAIN only."""
import argparse
from collections import Counter
import hashlib
import inspect
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from v94_r4_experience_prepare import read,ref,sha,write
import v98_wme_task_predict as original


def collect(root,out):
    """Reuse the original actual-wire/ten-ACK mask and excluded populations."""
    src=inspect.getsource(original.run);end=src.index('    scenes=sorted(')
    src=src[:end]+'    return records,support,dict(miss)\n'
    old="out=root/'V98/WM_E_TASK_01'";assert src.count(old)==1;src=src.replace(old,"out=root/'V914/RESPONSE_01'")
    # Only evaluator diagnostics; none enters X, response selection or fitting.
    old="horizon=horizon*2,x=x,extension=extension,y=label,B0=b0,B1=b1))"
    new="horizon=horizon*2,x=x,extension=extension,y=label,B0=b0,B1=b1,query_native_tick=t,current_grasp=bool(s['native_grasp'])))"
    assert src.count(old)==1;src=src.replace(old,new)
    ns=dict(original.__dict__);ns['__file__']=__file__
    exec(compile(src,'<V914-original-causal-wire-reader-only>','exec'),ns)
    write(out/'READER_IDENTITY.json',dict(original=ref(Path(original.__file__)),bound_reader_SHA256=hashlib.sha256(src.encode()).hexdigest(),
         original_masks_and_protected_scenes_unchanged=True,only_extra_field_is_posthoc_current_grasp=True))
    return ns['run'](root)


def fit_model(X,Y,train):
    mean=X[train].mean(0);scale=np.maximum(X[train].std(0),1e-6)
    A=np.c_[np.ones(train.sum()),(X[train]-mean)/scale];penalty=np.eye(A.shape[1]);penalty[0,0]=0
    coef=np.linalg.solve(A.T@A+penalty,A.T@Y[train])
    assert np.isfinite(coef).all()
    return dict(mean=mean,scale=scale,coef=coef,train_z=(X[train]-mean)/scale)


def predict(model,X):return np.c_[np.ones(len(X)),(X-model['mean'])/model['scale']]@model['coef']


def rms(errors):return float(np.sqrt(np.mean(np.sum(np.asarray(errors)**2,axis=1))))


def run(root):
    begin=time.monotonic();out=root/'V914/RESPONSE_01';out.mkdir(mode=0o700)
    prior=read(root/'V98/WM_E_TASK_01/PRESPEC_BEFORE_RESULTS.json')
    write(out/'PRESPEC_BEFORE_RESULTS.json',dict(prior,source=ref(Path(__file__)),
        plan_SHA='0d3bc20e6db191fcd80bad64043fe3ad87a4275c',same20_input_dimensions_both_arms=True,
        P0='B2_14_PLUS6_ZERO',P6='B2_14_PLUS_CURRENT_BASE6',response_target='ACTUAL_WORLD_TCP_DELTA3',
        base6_order=['mount_height','pitch','roll','vx_yaw_world','vy_yaw_world','wz_body'],
        normalizer_train_fold_only=True,lambda_fixed=1.,horizons=[50,150,500],support_q=.95,
        gate_500ms_improvement=.05,F2_max_degradation=0.,other_family_max_degradation=.10,
        D0_D2_confirmation_data_used=False,closed_form_CPU_not_SFT=True))
    records,support,missing=collect(root,out);scenes=sorted({r['scene']for r in records});assert len(scenes)==14
    folds=[];aggregate={};families={};kinds={};grasp={};models={};NN={};fits=0
    save={}
    for horizon in [50,150,500]:
        rows=[r for r in records if r['horizon']==horizon]
        X=np.asarray([r['x']for r in rows]);E=np.asarray([r['extension'][:6]for r in rows]);Y=np.asarray([r['y'][:3]for r in rows]);G=np.array([r['scene']for r in rows])
        assert X.shape[1]==14 and E.shape[1]==6
        for arm in ['P0','P6']:
            XX=np.c_[X,np.zeros_like(E)if arm=='P0'else E];distances=[]
            for held in scenes:
                train=G!=held;test=G==held
                if not train.any()or not test.any():continue
                m=fit_model(XX,Y,train);fits+=1;pred=predict(m,XX[test]);err=Y[test]-pred
                z=(XX[test]-m['mean'])/m['scale'];d=cKDTree(m['train_z']).query(z,k=1)[0];distances.extend(d.tolist())
                aggregate.setdefault((horizon,arm),[]).extend(err)
                for row,e in zip([r for r,t in zip(rows,test)if t],err,strict=True):
                    families.setdefault((horizon,arm,row['family']),[]).append(e)
                    kinds.setdefault((horizon,arm,row['kind']),[]).append(e)
                    grasp.setdefault((horizon,arm,'CURRENT_GRASP'if row['current_grasp']else'UNGRASPED'),[]).append(e)
                folds.append(dict(horizon=horizon,arm=arm,scene=held,train=int(train.sum()),test=int(test.sum()),TCP_RMSE_m=rms(err),NN_distance=d.tolist()))
            threshold=float(np.quantile(distances,.95));m=fit_model(XX,Y,np.ones(len(rows),bool));fits+=1
            for name,value in m.items():save[f'{arm}_{horizon}_{name}']=value
            save[f'{arm}_{horizon}_NN95']=np.array(threshold)
            NN[(horizon,arm)]=threshold
        # Preserve actual row identity and train roles for deploy-input audits.
        save[f'X14_{horizon}']=X;save[f'BASE6_{horizon}']=E;save[f'Y_TCP3_{horizon}']=Y
        save[f'G_SCENE_{horizon}']=G
    with(out/'MODELS_AND_INPUTS.private.npz').open('xb')as f:np.savez_compressed(f,**save)
    summary={f'{h}_{a}':dict(rows=len(e),TCP_RMSE_m=rms(e),NN95=NN[h,a])for(h,a),e in aggregate.items()}
    byfamily={f'{h}_{a}_{fam}':dict(rows=len(e),TCP_RMSE_m=rms(e))for(h,a,fam),e in families.items()}
    benefit=1-rms(aggregate[500,'P6'])/rms(aggregate[500,'P0'])
    degradation={fam:rms(families[500,'P6',fam])/rms(families[500,'P0',fam])-1 for fam in ['F1','F2']}
    gate=benefit>=.05 and degradation['F2']<=0 and degradation['F1']<=.10
    write(out/'RESPONSE_MODEL_ACTUAL.json',dict(schema='V914_MATCHED_EXECUTION_RESPONSE_ACTUAL',plan_SHA='0d3bc20e6db191fcd80bad64043fe3ad87a4275c',
        episodes=support,used_episodes=len(support),scene_groups=len(scenes),original_mask_missing=missing,
        aggregate=summary,by_family=byfamily,by_kind={f'{h}_{a}_{k}':dict(rows=len(e),TCP_RMSE_m=rms(e))for(h,a,k),e in kinds.items()},
        by_current_grasp={f'{h}_{a}_{k}':dict(rows=len(e),TCP_RMSE_m=rms(e))for(h,a,k),e in grasp.items()},
        folds=folds,closed_form_fits=fits,benefit500=benefit,family_degradation=degradation,
        predeclared_prediction_gate_pass=bool(gate),models=ref(out/'MODELS_AND_INPUTS.private.npz'),
        same_architecture_and_only_base6_input_factor=True,ridge_lambda=1.,new_SLA_calls=0,optimizer_updates=0,physics_ticks=0,
        not_causal_control_or_task_success=True,online_port_and_finite_selector_and_probe_still_required=True,
        CPU_seconds=time.monotonic()-begin))
    print('V914_MATCHED_RESPONSE_CV_ACTUAL',summary,'benefit500',benefit,'families',degradation,'gate',gate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
