"""Pin actual grant, unchanged data, raw actors, real histories, and scoring."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned,validate_arrays,matched_visits
from v911_study import Inputs,write
from v911_native_cpu import NativeCase
from v912_r1_contract import PLAN,DEADLINE


def ref(p):return dict(path=str(p),sha256=sha(p))


def run(root):
    db=Inputs(root);grant=root/'V912/R1_USER_ALLOCATION_ACTUAL.json';g=read(grant)
    assert g['actual_grant']and g['plan_SHA']==PLAN
    out=root/'V912/PREPARED_01';assert not out.exists();out.mkdir(mode=0o700)
    b0=[];xx=[];norm=[];roster=[];contexts={}
    actor_map={r['id']:r for r in read(root/'F6/PACKETS_02/ACTORS.json')['rows']}
    data=root/'V910/F9_DATA_01';source=read(data/'CORE_BINDING.json')
    with np.load(pinned(source['dataset']))as f:arrays={k:f[k].copy()for k in f.files}
    old,new=validate_arrays(arrays,db.rows);visits=np.load(pinned(source['visits']))
    assert np.array_equal(visits,matched_visits(old,new))
    # Validate all 414 unchanged B0 motion representations without new heads.
    from scripts.pi0292.eval_contract import matrix10
    maximum=0.
    for i in range(414):
        B,_,_=db.values(i);T=matrix10(B)
        maximum=max(maximum,float(np.abs(T[:,:3,3]-arrays['base_position'][i]).max()),float(np.abs(T[:,:3,:3]-arrays['base_rotation'][i]).max()))
    assert maximum<1e-12
    indices=[i for i,r in enumerate(db.rows)if not r['head_train']or(r['origin']=='D9'and r['head_train'])]
    assert len(indices)==132
    for i in indices+[f'G02_{a["query"]:04d}'for a in db.anchors]:
        key=db.key(i);B,n,c=db.values(i);b0.append(B);norm.append(n);contexts[key]=c
        if isinstance(i,int):
            r=db.rows[i];xx.append(arrays['x'][i])
            if r['origin']=='OLD':
                actor=actor_map[r['actor_id']];packet=root/'F6/PACKETS_02'/actor['file'];assert sha(packet)==actor['SHA256']
                actual_noise=2026111200+actor['noise_id'];prompt=actor['prompt'];previous=c['previous_reference']
                scope='OLD_EXPOSED78'
            else:packet=pinned(r['input']);actual_noise=r['noise_key'];prompt=r['prompt'];previous=r['previous_reference'];scope='TRAIN42'if r['head_train']else'G01_EXPOSED12'
            phase=r['phase'];family=r['family'];group=r['group'];actorid=r.get('actor_id')
        else:
            anchor=next(a for a in db.anchors if f'G02_{a["query"]:04d}'==i)
            with np.load(pinned(anchor['B0_source']))as f:xx.append(f['x'][0].copy())
            packet=pinned(anchor['source']['input']);actual_noise=531970000+anchor['query']
            previous=c['previous_reference'];prompt=read(Path(c['spec_path']))['language']
            request=read(Path(c['case']).parent/'worker/ipc/REQUEST.json')['request']
            assert prompt==request['language']
            phase=None;family='F2';group='G02';actorid=None;scope='G02_NO_EXECUTED_TEACHER_LABEL'
        roster.append(dict(id=key,dataset_row=i if isinstance(i,int)else None,scope=scope,actor_id=actorid,
            phase=phase,family=family,group=group,packet=ref(packet),prompt=prompt,actual_noise_key=int(actual_noise),
            previous_reference=previous,context_status=c['context_status']))
    assert dict(Counter(r['scope']for r in roster))==dict(OLD_EXPOSED78=78,TRAIN42=42,G01_EXPOSED12=12,G02_NO_EXECUTED_TEACHER_LABEL=4)
    def choose(family,group):return next(r['id']for r in roster if r['scope']=='OLD_EXPOSED78'and r['family']==family and r['group']==group and r['context_status']=='COMPLETE')
    full=[dict(step=0,id=choose('F1','APPROACH_DESCEND')),dict(step=0,id=choose('F2','CLOSE')),
        dict(step=100,id=choose('F1','LIFT')),dict(step=100,id='ROW_402'),dict(step=100,id='G02_0020'),
        dict(step=250,id=choose('F2','HOLD')),dict(step=250,id='ROW_360'),dict(step=250,id='ROW_381')]
    write(out/'EVALUATION_ROSTER.private.json',dict(rows=roster,full_checks=full,head_calls_max=408,
        extra_frozen_components=24,total_components_max=432,
        full_check_R1_replaces_ordinary_same_input_endpoint_call=True,
        full_check_recomputed_intermediate_differences_reported_not_hidden=True))
    with(out/'EVALUATION_CACHE.npz').open('xb')as f:np.savez_compressed(f,x=np.stack(xx),base=np.stack(b0),normalized=np.stack(norm))
    write(out/'CONTEXTS.private.json',contexts)
    # Bind the actual scorer, not a guessed legacy path. This precedes training.
    import v92_diag_eval as score
    scorer=Path(score.__file__);assert sha(scorer)=='6bf014ca9f13337943075fe33f37a5bb97014df06860b0b6be05b47fd0a48da3'
    baseline={}
    for j,r in enumerate(roster):
        case=NativeCase(contexts[r['id']],norm[j],out/r['id']);value=case.compile(b0[j]);baseline[r['id']]=value
    assert Counter(v['status']for v in baseline.values())==dict(PASS=128,UNKNOWN=8)
    write(out/'BASELINE136.private.json',baseline)
    existing=read(root/'V93/F7_B/HEAD_EVAL_01/STEP0250_ACTUAL.json')
    stage={r['id']:dict(original_metrics=r.get('original_metrics'),P10_change_mm=r['P10_change_mm'],
        teacher_P10_change_mm=r['teacher_P10_change_mm'],family=r['family'],group=r['group'])for r in existing['rows']}
    write(out/'ORIGINAL_STAGE_BASELINE.private.json',stage)
    behavior=read(root/'V97/D9_ROSTER.json')['behavior'];custody={}
    for key in ['Control_complete','Control_inference','head_binding','head_complete']:
        p=pinned(behavior[key]);dest=out/(key+'.json');shutil.copyfile(p,dest);custody[key]=ref(dest)
    b=dict(schema='V912_R1_ACTUAL_COLD_BINDING',plan_SHA=PLAN,formal_steps_max=250,engineering_updates_max=2,
        user_allocation=ref(grant),dataset=source['dataset'],rows=source['rows'],visits=source['visits'],
        native_data_admission=source['real_D9_admission'],evaluation_roster=ref(out/'EVALUATION_ROSTER.private.json'),
        evaluation_cache=ref(out/'EVALUATION_CACHE.npz'),contexts=ref(out/'CONTEXTS.private.json'),
        baseline_vector=ref(out/'BASELINE136.private.json'),original_stage_baseline=ref(out/'ORIGINAL_STAGE_BASELINE.private.json'),
        original_scorer=ref(scorer),method=ref(root/'V911/FINAL_DELIVERY_04/METHOD_PRELOCK.json'),
        frozen_behavior=custody,actual_Core_behavior=behavior,execution_deadline_epoch=DEADLINE,
        gate100_path='HOPPER_PATH_BOUND_BEFORE_DISPATCH',code_hashes={p.name:sha(p)for p in Path(__file__).parent.glob('v912*.py')},
        original_contract_SHA256=sha(Path(__file__).parent/'v97_f9_dataset_contract.py'),
        gate100=dict(F1_prior_raw_motion_pass_vector_retained=True,F1_CLOSE_positive_progress_retained=True,
            known_B0_legal_no_new_final_L1_rejection=True,all_11_jaw_times_preserved=True,
            full_restore_and_finite=True,no_25percent_early_position_gate=True),
        step250_primary=dict(population='G01_EXPOSED12_ALL120_P10_POINTS',RMS_ratio_max=.75,original_baseline_mm=1.1331536327549896),
        no_new_physics_or_second_scheduler=True)
    write(out/'CORE_BINDING.json',b)
    write(out/'PREPARATION_ACTUAL.json',dict(schema='V912_PRETRAIN_COLD_PREPARATION_ACTUAL',epoch=time.time(),
        data_rows=414,TRAIN_rows=324,fit_old=282,fit_new_genuine=42,regression_old=78,regression_G01=12,
        masks_unchanged=True,visits250x64_unchanged=True,maximum_B0_motion_error=maximum,
        baseline_PASS=128,baseline_UNKNOWN=8,scorer=ref(scorer),full_check_roster=full,
        evaluation_calls_max=432,models_called=0,optimizer_updates=0,physics_ticks=0,
        binding=ref(out/'CORE_BINDING.json')))
    print('R1_COLD_PREPARED136_B0_128PASS8UNKNOWN_NO_NEW_CALLS',full,flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]);from v97_d9_native_entry import entry
    entry().bind_native(read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(root);assert not effects
