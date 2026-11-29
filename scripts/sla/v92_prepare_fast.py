"""F0: seal actual SLA-only M_FREE20 reader,2K bank and independent rosters.

No new full8245 scan, no physics, model or optimizer. Read only the1419 fixed
training windows, preserve original real-input identities, retokenize fresh
TRAIN-only stats. Event/family/episode-stratified sampling is explicit.
"""
import argparse,hashlib,json,os,shutil,tarfile,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write,WORK

PLAN='3af4c69f74f1e907bc520fc32655918d72cfdd48'
def group(phase):
    return 'APPROACH_DESCEND'if phase in('PREGRASP','DESCEND')else phase

def run(root):
    from v71_c1_combined_reader import build,fingerprint
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles,pad32
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer,observation
    out=root/'F0';out.mkdir(mode=0o700);start=time.monotonic()
    old=root.parent/'sla-v9-base-multisource-20261129-01'
    a3=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20'
    expected={'MANIFEST.json':'e7afd53d32ccfde2a65de8627cd15c9fc271c7bff86d28b79aa1d43fb64918bc',
              'STATISTICS.json':'517edb65b91f73298b07df351ab809a679ffab378579a06dd374f914d6580505',
              'NUMERIC.npz':'c65299513601f6f7cddb7607da6ed0dd2f4f01b2e58d48f6067ae93ad46ee3dd'}
    for n,h in expected.items():assert sha(a3/n)==h
    manifest=json.loads((a3/'MANIFEST.json').read_bytes());stats=json.loads((a3/'STATISTICS.json').read_bytes())
    numeric=np.load(a3/'NUMERIC.npz',allow_pickle=False);indices=numeric['original_combined_rows'];assert len(indices)==1419
    journal=[json.loads(l)for l in(old/'P2_TARGET/FULL_READER_ROWS.jsonl').read_text().splitlines()]
    target,_,_,receiver=build(WORK);token_path=Path(receiver['tokenizer']['path']);assert sha(token_path)==receiver['tokenizer']['sha256']
    tokenizer=Tokenizer(str(token_path));newq={k:Quantiles(v['q01'],v['q99'])for k,v in stats['roles'].items()}
    folder=out/'PACKAGE';folder.mkdir();write(folder/'DATA_IDENTITY.json',dict(plan=PLAN,A3_members=expected,
        original_input_journal_sha256=sha(old/'P2_TARGET/FULL_READER_ROWS.jsonl'),tokenizer_sha256=sha(token_path),
        mode='M_FREE',task='HOLD-blue',camera_contract='original body + logical-left physical wrist; right masked',
        active_physical_channels=7,full_FM_channels=32,query_s=.5,command_s=.05,physics_s=.002,H40=40,P10=10))
    np.save(folder/'state.npy',pad32(newq['state'].normalize(numeric['state7'])).astype(np.float32),allow_pickle=False)
    action=np.where(numeric['support'][...,None],pad32(newq['actions'].normalize(numeric['actions7'])).astype(np.float32),0.)
    np.save(folder/'actions.npy',action,allow_pickle=False);np.save(folder/'support.npy',numeric['support'],allow_pickle=False)
    np.save(folder/'original_rows.npy',indices,allow_pickle=False)
    copies={};tokens=np.zeros((2,len(indices),200),np.int32);token_masks=np.zeros_like(tokens,bool);rows=[];teacher=[]
    # Bind the actual historical task contract, not merely an M_FREE label.
    for ep in manifest['selected']:
        case=Path(ep['case']);p=case/'RESULT.private.json';assert sha(p)==ep['result_sha256'];r=json.loads(p.read_bytes())
        score=r['detail']['score'];assert r['completed']and not r['unsafe']and not r['technical_failure']and score['task_success']
        assert score['target_grasp']and score['maximum_lift_m']>=.02 and score['longest_grasp_lift_hold_s']>=1 and score['base_directional_motion_m']>=.08
        spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());assert r['condition']['mode']=='M_FREE'
        teacher.append(dict(episode=ep['episode'],family=ep['family'],scene_sha256=ep['scene_group_sha256'],result_sha256=sha(p),
            original_native_integrations=r['actual_native_integrations'],lift_m=score['maximum_lift_m'],hold_s=score['longest_grasp_lift_hold_s'],base_directional_motion_m=score['base_directional_motion_m'],
            original_task_success=True,original_mode='M_FREE',same_original_runtime_binary_sha256=spec['frozen_files'][spec['controller_binary']],
            scoring='ORIGINAL_GRASP_LIFT20_HOLD1_AND_DIRECTION80'))
    write(folder/'TEACHER_FEASIBILITY.json',dict(status='20_REAL_HISTORICAL_M_FREE_BLUE_HOLD_QUALIFIED; NEW_DEV_SCENES_STILL_REQUIRE_ADMISSION',episodes=teacher,new_native_attempts=0))
    with(folder/'ROWS.jsonl').open('x')as audit:
        for i,original in enumerate(indices):
            original=int(original);item=target[original];r=journal[original]
            # Verify original pixels, prompt, state, actions and masks exactly
            # before replacing only normalization-dependent tensors/tokens.
            obs,_=observation(item,tokenizer,drop_state=False)
            prior=dict(state=np.asarray(obs.state),tokens=np.asarray(obs.tokenized_prompt),token_mask=np.asarray(obs.tokenized_prompt_mask),
                images={k:np.asarray(v)for k,v in obs.images.items()},image_masks={k:np.asarray(v)for k,v in obs.image_masks.items()},
                image_padding_masks={k:np.asarray(v)for k,v in obs.image_padding_mask.items()},actions=item['actions'],support=numeric['support'][i],prompt=item['prompt'])
            assert fingerprint(prior)==r['actual_input_sha256'] and r['episode']==numeric['episode'][i]
            if i==0:
                for k,v in item['image'].items():
                    if item['image_mask'][k]:
                        copies[k]=np.lib.format.open_memmap(folder/(k+'.npy'),mode='w+',dtype=v.dtype,shape=(len(indices),*v.shape))
                for k,v in item['image_padding_mask'].items():
                    if item['image_mask'][k]:copies[k+'_padding']=np.lib.format.open_memmap(folder/(k+'_padding.npy'),mode='w+',dtype=v.dtype,shape=(len(indices),*v.shape))
                write(folder/'IMAGES.json',dict(slots={k:dict(active=bool(item['image_mask'][k]),shape=list(v.shape),dtype=str(v.dtype),
                    constant=None if item['image_mask'][k]else int(np.asarray(v).flat[0]))for k,v in item['image'].items()}))
            for k,v in item['image'].items():
                if item['image_mask'][k]:copies[k][i]=v;copies[k+'_padding'][i]=item['image_padding_mask'][k]
                else:assert np.all(v==np.asarray(v).flat[0])
            s=pad32(newq['state'].normalize(numeric['state7'][i])).astype(np.float32)
            for drop in(0,1):tokens[drop,i],token_masks[drop,i]=tokenizer(item['prompt'],s,drop_state=bool(drop))
            rr=dict(local_row=i,original_row=original,episode=r['episode'],anchor=r['anchor'],phase=r['phase_audit_only'],
                family=next(e['family']for e in manifest['selected']if e['episode']==r['episode']),group=group(r['phase_audit_only']),
                original_input_sha256=r['actual_input_sha256'],support=r['support'],scene_sha256=r['scene_group_sha256'])
            rows.append(rr);audit.write(json.dumps(rr)+'\n')
            if i%200==0:print('V92_REAL_SUBSET_READ',i+1,1419,flush=True)
    for v in copies.values():v.flush()
    np.save(folder/'tokens.npy',tokens,allow_pickle=False);np.save(folder/'token_masks.npy',token_masks,allow_pickle=False)
    # Every batch: 4 event groups x2 task-direction families x8 =64.
    pools=defaultdict(lambda:defaultdict(list))
    for r in rows:pools[r['group'],r['family']][r['episode']].append(r['local_row'])
    bank=np.empty((2000,64),np.int32);streams=np.empty((2000,64,5,2),np.uint32)
    groups=('APPROACH_DESCEND','CLOSE','LIFT','HOLD')
    for step in range(2000):
        chosen=[]
        for gi,g in enumerate(groups):
            for fi,f in enumerate(('F1','F2')):
                byep=pools[g,f];eps=sorted(byep);assert len(eps)>=8
                rng=np.random.default_rng(np.random.SeedSequence([529910,step,gi,fi]))
                for e in rng.choice(eps,8,replace=False):chosen.append(int(rng.choice(byep[e])))
        assert len(set(chosen))==64;bank[step]=np.random.default_rng(np.random.SeedSequence([529910,step,77])).permutation(chosen)
        for slot in range(64):
            for stream in range(5):streams[step,slot,stream]=np.random.SeedSequence([529910,step,slot,stream,92]).generate_state(2)
    np.save(folder/'BANK2000.npy',bank,allow_pickle=False);np.save(folder/'RNG_KEYS2000.npy',streams,allow_pickle=False)
    diag=[];used=set()
    for g in groups:
        options=sorted([r for r in rows if r['group']==g],key=lambda r:hashlib.sha256(f'529910|DIAG24|{r["episode"]}|{r["anchor"]}'.encode()).digest())
        selected=[];seen=set()
        for r in options:
            if r['episode']in seen:continue
            selected.append(r);seen.add(r['episode'])
            if len(selected)==6:break
        assert len(selected)==6;diag.extend(selected)
    write(folder/'DIAG24.json',dict(role='TRAIN_MECHANISM_ONLY_NOT_INDEPENDENT_TEST',rows=diag,all4phases=True,
        candidate_checkpoints=[100,250,500,1000],raw_EMA_choice='RAW_PRIMARY_EMA_DIAGNOSTIC_ONLY',noise_seed=529910))
    protected=json.loads((WORK/'v63-place-core-code-01/PROTECTED_POPULATION.json').read_bytes());known={r['id']:r for r in protected['clusters']}
    evalrows=[];test=[]
    for family in('F1','F2'):
        for i,name in enumerate([f'CHV1-VAL-{family}-G00',f'CHV1-VAL-{family}-G01',f'CHV1-DEV-{family}-G00']):
            c=known[name];p=Path(c['scene']['path']);assert sha(p)==c['scene']['sha256']
            assert c['scene']['sha256']not in {r['scene_sha256']for r in rows}
            evalrows.append(dict(id=f'V92-DEV-{family}-{i}',family=family,original_population_id=name,
                scene=c['scene'],scoring_geometry=c['scoring_geometry'],robot_fingerprint=c['robot_fingerprint'],
                reset=int.from_bytes(hashlib.sha256(f'{PLAN}|DEV|{family}|{i}'.encode()).digest()[:4],'little'),
                model_noise_seed=int.from_bytes(hashlib.sha256(f'{PLAN}|NOISE|{family}|{i}'.encode()).digest()[:4],'little')%2**31,
                history='PROTECTED_HELDOUT_FROM_CURRENT_TRAIN; HISTORICAL_PROJECT_EVALUATION_EXPOSURE_POSSIBLE_NOT_CLAIMED_VIRGIN'))
    for family,i in [('F1',0),('F2',0),('F1',1)]:
        c=known[f'CHV1-CONF-{family}-G0{i}'];assert c['scene']['sha256']not in ({r['scene_sha256']for r in rows}|{r['scene']['sha256']for r in evalrows})
        test.append(dict(id=f'V92-TEST-{family}-{i}',source_population_id=c['id'],scene=c['scene'],family=family,
            noise_and_resets=[dict(reset=int.from_bytes(hashlib.sha256(f'{PLAN}|TEST|{family}|{i}|{j}'.encode()).digest()[:4],'little'),seed=529910+1000+4*i+37*(family=='F2')+j)for j in range(4)],
            role='LOCKED_NOT_AUTHORIZED_OR_NATIVE_QUALIFIED; A_GATE_STILL_REQUIRES_NEW_UNCONTAMINATED_LAYOUT_IDENTITY_AUDIT'))
    write(folder/'EVALUATION_ROSTER.json',dict(plan=PLAN,DEV=evalrows,TEST_LAYOUT_CANDIDATES=test,
        independent_from_current20_train=True,DEV_from_historically_protected_holdout=True,
        no_new_policy_outputs_seen=True,exact_eval_geometry_not_assumed_teacher_qualified=True,
        max_candidate_screens=2,cases_per_screen=6,matched_R4_max=6,teacher_max=6,
        scoring=dict(grasp=True,lift_m=.02,hold_s=1.,directional_base_m=.08,forbidden_contact_STOP=0),
        A_GATE_layout_independence_pending=True,no_reassign_train_remaining8_to_DEV=True))
    shutil.copyfile(a3/'STATISTICS.json',folder/'STATISTICS.json');shutil.copyfile(token_path,folder/'tokenizer.model')
    # Official source code archive is small, reproducibly materialized on Hopper.
    source=old/'P1_ASSETS/UPSTREAM';archive=out/'SLA_UPSTREAM_SOURCE.tar'
    with tarfile.open(archive,'x')as tar:
        for p in sorted((source/'SLA').rglob('*')):
            if p.is_file()and'__pycache__'not in p.parts:tar.add(p,arcname=str(p.relative_to(source)),recursive=False)
    receipt=dict(status='F0_REAL1419_TARGET_BATCH_2K_BANK_AND_SPLITS_SEALED_FOR_GPU_QUALIFICATION',plan=PLAN,
        code_sha256=sha(Path(__file__)),teacher20_actual_success=True,original_direction_requirement_m=.08,
        examples=len(rows),episodes=20,support_points=int(numeric['support'].sum()),new_subset_read_only=True,
        old_all8245_read_repeated=False,phase_counts=dict(Counter(r['phase']for r in rows)),
        bank_sha256=sha(folder/'BANK2000.npy'),bank_steps=2000,batch=64,
        per_step_group_counts={g:16 for g in groups},per_step_family_counts={'F1':32,'F2':32},
        intended_total_first1000_visits=64000,independent_episodes_not_visits=True,
        rng_streams=['augmentation','state_dropout','FM_noise','FM_tau','reserved_diagnostic'],
        manifest_files=[dict(file=str(p.relative_to(folder)),sha256=sha(p),bytes=p.stat().st_size)for p in sorted(folder.rglob('*'))if p.is_file()],
        upstream_source_tar=dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size),
        optimizer_updates=0,neural_model_calls=0,physics_ticks=0,wall_seconds=time.monotonic()-start)
    write(out/'ACTUAL.json',receipt);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
