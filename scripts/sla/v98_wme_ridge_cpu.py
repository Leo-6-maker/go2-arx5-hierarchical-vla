"""TRAIN-only scene-disjoint closed-form ARX/Ridge baseline, no neural/physical work."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write
from v98_execution_replay import summary,CHANNELS


def run(root):
    out=root/'V98/WM_E_RIDGE_01';assert not out.exists()
    replay=root/'V98/EXECUTION_REPLAY_01';public=read(replay/'PUBLIC_ACTUAL.json');details=read(replay/'FORECAST_ROWS.private.json')
    meta={x['id']:x for x in public['episodes']};assert len(meta)==len(details)==28
    roster=read(root/'V96/ROSTER.json');proposal=read(root/'V97/PLAN/REGISTRY.json')
    protected_scenes={c['source_scene']['sha256']for c in roster['cards']if c['critic_role']=='HELDOUT'}
    correction_scene=proposal['all_new_native_ids'][2]['scene_SHA256'];protected_scenes.add(correction_scene)
    held_ep={r['episode']for r in read(root/'F6/CACHE_02/ROWS.json')if r['head_validation_episode']}
    head_seen={meta[e]['scene_SHA256']for e in held_ep if e in meta};protected_scenes|=head_seen
    # Do not infer heldout episode identity from similar names or row order.
    unresolved=sorted(e for e in held_ep if e not in meta)
    assert not unresolved,'RESOLVE_PROTECTED_HEAD_EPISODE_IDENTITIES_BEFORE_FIT'
    allowed=[e for e in details if meta[e['id']]['scene_SHA256']not in protected_scenes]
    scenes=sorted({meta[e['id']]['scene_SHA256']for e in allowed});assert len(scenes)>=4
    folds=[];aggregate={};saved=[];fitcount=0
    for horizon in [25,75,250]:
        samples=[]
        for ep in allowed:
            selected=[r for r in ep['rows']if r['horizon_ticks']==horizon];lookup={r['native_tick']:r for r in selected}
            for r in selected:
                prior=lookup.get(r['native_tick']-25)
                if prior is None:continue
                y=np.asarray(r['state']);old=np.asarray(prior['state']);u=np.asarray(r['command_after_known_config_clip']);old_u=np.asarray(prior['command_after_known_config_clip'])
                x=np.r_[y,y-old,u,old_u] # 24 causal dimensions; no future commands, phase or object truth.
                target=np.asarray(r['label'])-y
                samples.append(dict(x=x,target=target,current=y,historical=np.asarray(r['historical_first_order']),
                    scene=meta[ep['id']]['scene_SHA256'],episode=ep['id']))
        X=np.asarray([r['x']for r in samples]);D=np.asarray([r['target']for r in samples]);sg=np.asarray([r['scene']for r in samples])
        for held in scenes:
            train=sg!=held;test=sg==held
            if not train.any()or not test.any():continue
            mu=X[train].mean(0);sd=X[train].std(0);sd=np.where(sd>1e-8,sd,1.)
            xtrain=np.c_[np.ones(train.sum()),(X[train]-mu)/sd];xtest=np.c_[np.ones(test.sum()),(X[test]-mu)/sd]
            penalty=np.eye(xtrain.shape[1]);penalty[0,0]=0.
            coefficients=np.linalg.solve(xtrain.T@xtrain+penalty,xtrain.T@D[train]);fitcount+=1
            assert np.isfinite(coefficients).all()
            prediction=xtest@coefficients
            y=np.asarray([r['current']for r,t in zip(samples,test)if t]);truth=y+D[test]
            hp=np.asarray([r['historical']for r,t in zip(samples,test)if t])
            predictions=dict(persistence=y,historical_first_order=hp,ARX_RIDGE_FIXED_LAMBDA1=y+prediction)
            episodes=sorted({r['episode']for r,t in zip(samples,test)if t});train_eps={r['episode']for r,t in zip(samples,train)if t}
            assert not set(episodes)&train_eps
            metrics={name:summary(truth-p)for name,p in predictions.items()}
            for name,p in predictions.items():aggregate.setdefault((horizon,name),[]).extend(truth-p)
            folds.append(dict(horizon_ms=horizon*2,held_scene_SHA256=held,held_episodes=episodes,
                train_scenes=len(set(sg[train])),train_episodes=len(train_eps),train_rows=int(train.sum()),held_rows=int(test.sum()),metrics=metrics,
                normalization_fit_on_train_only=True,no_episode_or_scene_overlap=True))
            saved.append(dict(horizon=horizon,held_scene=held,mean=mu.tolist(),scale=sd.tolist(),coefficients=coefficients.tolist()))
    assert fitcount==3*len(scenes)
    out.mkdir(mode=0o700)
    write(out/'REGRESSION_COEFFICIENTS_DIAGNOSTIC_ONLY.private.json',saved)
    value=dict(schema='SLA_V98_WM_E_SCENE_DISJOINT_LINEAR_BASELINE_CPU_ACTUAL',client_date_sgt='2026-12-01',
        source_SHA256=sha(Path(__file__)),replay_SHA256=sha(replay/'PUBLIC_ACTUAL.json'),channels=CHANNELS,
        numerical_units=['m/s','m/s','rad/s','m','rad','rad'],features='CURRENT6 + CURRENT_MINUS_PAST50MS6 + CURRENT_COMMAND6 + PAST_COMMAND6',
        source='EXISTING_TRAIN_COMPLETE_SAFE_PREFIXES_ONLY_NO_POST_STOP_LABELS',
        source_episodes_before_exclusion=28,used_episodes=len(allowed),used_scene_groups=len(scenes),
        excluded_protected_scene_SHA256=sorted(protected_scenes),excluded_episodes=[e['id']for e in details if e not in allowed],
        protected_original_critic_scenes_excluded=True,protected_new_D9_correction_heldout_scene_excluded=True,
        protected_old_head_heldout_episode_scenes_excluded=True,no_independent_release_or_DEV_TEST_used=True,
        split='LEAVE_ONE_WHOLE_SCENE_OUT_ALL_EPISODES_TOGETHER_WITHIN_ORIGINAL_TRAIN_POOL',
        held_scene_not_used_for_fit_or_normalization=True,
        horizons_ms=[50,150,500],fixed_hyperparameter=dict(ridge_lambda=1.,search_trials=0),
        actual_closed_form_regression_fits=fitcount,neural_optimizer_updates=0,FM_or_head_training_updates=0,
        aggregate=[dict(horizon_ms=k[0]*2,model=k[1],metrics=summary(v))for k,v in sorted(aggregate.items())],folds=folds,
        prefix_within_episode_overlap_retained_not_independent_samples=True,report_weight='POOLED_ROWS_NOT_SUCCESS_RATE',
        command_join_limit_from_replay_preserved=True,not_exact_driver_or_selected_policy_identity=True,
        no_model_expansion_or_actual_control_or_new_task_success_claim=True,
        no_new_neural_calls=True,physics_ticks=0,camera_renders=0,static_FK_calls=0,
        CPU_regression_is_diagnostic_not_authorized_F10_or_F9_or_RECAP_training=True)
    write(out/'PUBLIC_ACTUAL.json',value)
    print('V98_WME_RIDGE',len(allowed),'EPISODES',len(scenes),'SCENES',fitcount,'CLOSED_FORM_FITS_NO_NEURAL_OR_PHYSICS')
    for row in value['aggregate']:
        print(row['horizon_ms'],row['model'],'RMSE',row['metrics']['RMSE'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
