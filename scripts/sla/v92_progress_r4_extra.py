"""Protected R4 original provider on the new sealed extra24 TRAIN inputs/noise.

R4 retains its original state/action statistics and direct-PRNG-key sampler.
V92 logical IDs use a2026111200 offset; only R4's key argument is mapped so
the actual noise tensor exactly matches the already recorded Control250.
"""
import argparse,hashlib,importlib.util,json,os,time
from contextlib import closing
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK,sha,write
from v92_diag_eval import score,append,GPU,LOCK,PLAN

def run(root,panel='EXTRA'):
    from m38_gpu_preflight_v1 import bind_imports,check_gpu
    from scripts.pi0292.durable import OwnerLock
    import jax
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    suffix='_SHARED_AUTHORITY.json'if os.environ.get('V92_SHARED_PROFILE')=='F5_60_CURRENT_MATCHED'else'_AUTHORITY.json'
    authority=root/f'F5_R4_{panel}{suffix}';allocation=json.loads(authority.read_bytes())
    assert allocation['plan']=='89e03b01fc761acbb27999cf3aa83a591a1c7909' and allocation['requested_calls']==24 and allocation['prior_fixed_offline_actual']+24<=1800
    proof=WORK/'V7-POSTRESET-EXPERT-37-01/REGISTRY.json';assert sha(proof)=='5ad324eb7d8c9377ea3139d5bee8eaa8ed04a60fa98878e0630150aec6500d0a'
    original=json.loads(proof.read_bytes());specpath=Path(original['worker']['path']);assert sha(specpath)==original['worker']['sha256']
    spec=json.loads(specpath.read_bytes());bind_imports(spec)
    from scripts.sla.core_hopper_native_scope import accepted
    from scripts.sla.hopper_site import pinned
    from go2arx5_vla.sla_adapter.adapt5k_data import AdaptTargetDataset
    from openpi_client.image_tools import resize_with_pad
    source=original['original_provider']['provider_source'];path=Path(source['path']);assert sha(path)==source['sha256']
    ms=importlib.util.spec_from_file_location('v92_protected_original_r4_provider',path);module=importlib.util.module_from_spec(ms);ms.loader.exec_module(module)
    folder=root/('F5_EXTRA24_PACKETS'if panel=='EXTRA'else'F3_DIAG24_PACKETS');manifest=folder/'ACTOR_MANIFEST.json';actors=json.loads(manifest.read_bytes())['packets']
    contexts=json.loads((folder/'SCORING_CONTEXT.private.json').read_bytes());assert contexts['actor_manifest_sha256']==sha(manifest)
    candidate_path=root/f'F5_CONTROL_{panel}_STEP0250_01/ACTUAL.json'
    candidate=json.loads(candidate_path.read_bytes());assert candidate['actual_model_calls']==24
    prior={r['id']:r for r in candidate['rows']};out=root/f'F5_R4_{panel}_STEP0250_01';assert not out.exists()
    with closing(OwnerLock(LOCK)):
        if os.environ.get('V92_SHARED_PROFILE')=='F5_60_CURRENT_MATCHED':
            resources=check_gpu(GPU,20610813132,32*1024**3)
            qualified=json.loads((root/'F5_R4_SHARED_RESOURCE_PROBE_01/ACTUAL.json').read_bytes());assert qualified['resource_pass']
        else:resources=check_gpu(GPU,25763516416,36*1024**3)
        assert jax.default_backend()=='gpu'and len(jax.devices())==1;out.mkdir(mode=0o700)
        write(out/'INTENT.json',dict(plan=PLAN,scope='F5_R4_MATCHED_EXTRA24_TRAIN_ACTUAL_NOISE_TENSORS',max_new_calls=24,
            actor_manifest_sha256=sha(manifest),candidate_actual_sha256=sha(candidate_path),
            original_provider_source=source,authority_sha256=sha(authority),resources=resources,
            noise_mapping='R4_DIRECT_PRNG_KEY=2026111200+V92_LOGICAL_ID',not_changed_R4_sampler=True,optimizer_updates=0,physics_ticks=0))
        try:
            _,_,receiver=accepted(spec);target_spec=pinned(receiver['input'])['target_D1']
            target=AdaptTargetDataset(target_spec['legacy'],target_spec['captures'],resize_with_pad=resize_with_pad);target.bind_state(target_spec['statistics'])
            r4root=Path(original['original_provider']['root']);digest=original['original_provider']['manifest_sha256'];assert sha(r4root/'CHECKPOINT.json')==digest
            clock=time.monotonic();model=module.provider_from_manifest(r4root,json.loads((r4root/'CHECKPOINT.json').read_bytes()),receiver['model'],target,receiver['tokenizer']['path'])
            write(out/'LOAD_ACTUAL.json',dict(model_manifest_sha256=digest,provider_source=source,seconds=time.monotonic()-clock,statistics='ORIGINAL_R4_STATISTICS'))
            rows=[]
            for actor,context in zip(actors,contexts['rows'],strict=True):
                assert actor['id']==context['id']and actor['sha256']==prior[actor['id']]['packet_sha256']
                packet=folder/actor['file'];assert sha(packet)==actor['sha256']
                with np.load(packet,allow_pickle=False)as f:values={k:f[k]for k in f.files}
                observed=[];original_infer=model.infer
                def capture(*args):observed.append(hashlib.sha256(np.asarray(args[-1]).tobytes()).hexdigest());return original_infer(*args)
                model.infer=capture;noise=2026111200+actor['noise_id']
                append(out/'MODEL_CALLS.jsonl',dict(kind='START',id=actor['id'],logical_noise_id=actor['noise_id'],R4_actual_key=noise))
                try:result=model.predict(values['state_eef10'],[values['body_rgb'],values['wrist_rgb']],actor['prompt'],values['T_policy_from_mount'],noise_id=noise,previous_reference=actor['previous_reference'])
                finally:model.infer=original_infer
                assert observed==[prior[actor['id']]['actual_noise_sha256']],observed
                action=result['physical_H40'];assert action.shape==(40,10)and np.isfinite(action).all()
                p=out/(actor['id']+'.npz')
                with p.open('xb')as f:np.savez(f,physical_H40=action,normalized=result['normalized'])
                append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',id=actor['id'],actual_noise_sha256=observed[0],output_sha256=sha(p)))
                metrics=score(action,values,context,actor['previous_reference']);row=dict(id=actor['id'],group=context['group'],phase=context['phase'],family=context['family'],
                    packet_sha256=actor['sha256'],actual_noise_sha256=observed[0],metrics=metrics,output_sha256=sha(p))
                rows.append(row);write(out/(actor['id']+'.json'),row);print('F5_R4_EXTRA_MATCHED_DIAG',actor['id'],metrics['original_envelope']['original_full_H40_pass'],not metrics['jaw']['original_execution_speed_exceeded'],flush=True)
            pairs=[]
            for row in rows:
                c=prior[row['id']];r=row['metrics'];p=c['metrics']
                rl=r['original_envelope']['original_full_H40_pass']and not r['jaw']['original_execution_speed_exceeded'];cl=p['original_envelope']['original_full_H40_pass']and not p['jaw']['original_execution_speed_exceeded']
                pairs.append(dict(id=row['id'],group=row['group'],R4_legal=rl,Control250_legal=cl,new_illegal_where_R4_legal=rl and not cl))
            write(out/'ACTUAL.json',dict(status='F5_R4_EXTRA24_ORIGINAL_PROVIDER_ACTUAL_NOISE_MATCHED_BASELINE_COMPLETE',rows=rows,pairs=pairs,
                actual_new_model_calls=24,fixed_offline_cumulative=allocation['prior_fixed_offline_actual']+24,new_illegal_Control250=sum(p['new_illegal_where_R4_legal']for p in pairs),
                R4_legal=sum(p['R4_legal']for p in pairs),Control250_legal=sum(p['Control250_legal']for p in pairs),
                all24_actual_noise_tensor_SHA_matched=True,original_R4_statistics_and_provider=True,optimizer_updates=0,physics_ticks=0,native_attempts=0))
        except BaseException as exc:
            write(out/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),ledger=str(out/'MODEL_CALLS.jsonl'),do_not_repeat_unknown=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--panel',choices=('FIXED','EXTRA'),default='EXTRA');run(**vars(p.parse_args()))
