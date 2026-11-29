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

def run(root):
    from m38_gpu_preflight_v1 import bind_imports,check_gpu
    from scripts.pi0292.durable import OwnerLock
    import jax
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    authority=root/'F5_R4_SHARED_PROBE_AUTHORITY.json';allocation=json.loads(authority.read_bytes())
    assert allocation['plan']=='89e03b01fc761acbb27999cf3aa83a591a1c7909' and allocation['requested_calls']==1 and allocation['prior_fixed_offline_actual']+1<=1800
    proof=WORK/'V7-POSTRESET-EXPERT-37-01/REGISTRY.json';assert sha(proof)=='5ad324eb7d8c9377ea3139d5bee8eaa8ed04a60fa98878e0630150aec6500d0a'
    original=json.loads(proof.read_bytes());specpath=Path(original['worker']['path']);assert sha(specpath)==original['worker']['sha256']
    spec=json.loads(specpath.read_bytes());bind_imports(spec)
    from scripts.sla.core_hopper_native_scope import accepted
    from scripts.sla.hopper_site import pinned
    from go2arx5_vla.sla_adapter.adapt5k_data import AdaptTargetDataset
    from openpi_client.image_tools import resize_with_pad
    source=original['original_provider']['provider_source'];path=Path(source['path']);assert sha(path)==source['sha256']
    ms=importlib.util.spec_from_file_location('v92_protected_original_r4_provider',path);module=importlib.util.module_from_spec(ms);ms.loader.exec_module(module)
    folder=root/'F3_DIAG24_PACKETS';manifest=folder/'ACTOR_MANIFEST.json';actors=json.loads(manifest.read_bytes())['packets']
    contexts=json.loads((folder/'SCORING_CONTEXT.private.json').read_bytes());assert contexts['actor_manifest_sha256']==sha(manifest)
    candidate=json.loads((root/'F4_CONTROL_DIAG_STEP0250_03/ACTUAL.json').read_bytes());assert len(candidate['rows'])==24
    prior={r['id']:r for r in candidate['rows']};out=root/'F5_R4_SHARED_RESOURCE_PROBE_01';assert not out.exists()
    with closing(OwnerLock(LOCK)):
        resources=check_gpu(GPU,20610813132,32*1024**3)
        assert jax.default_backend()=='gpu'and len(jax.devices())==1;out.mkdir(mode=0o700)
        write(out/'INTENT.json',dict(plan=PLAN,scope='F5_R4_ONE_KNOWN_INPUT_SHARED_RESOURCE_QUALIFICATION',max_new_calls=1,
            actor_manifest_sha256=sha(manifest),candidate_actual_sha256=sha(root/'F4_CONTROL_DIAG_STEP0250_03/ACTUAL.json'),
            original_provider_source=source,authority_sha256=sha(authority),resources=resources,
            noise_mapping='R4_DIRECT_PRNG_KEY=2026111200+V92_LOGICAL_ID',not_changed_R4_sampler=True,optimizer_updates=0,physics_ticks=0))
        try:
            _,_,receiver=accepted(spec);target_spec=pinned(receiver['input'])['target_D1']
            target=AdaptTargetDataset(target_spec['legacy'],target_spec['captures'],resize_with_pad=resize_with_pad);target.bind_state(target_spec['statistics'])
            r4root=Path(original['original_provider']['root']);digest=original['original_provider']['manifest_sha256'];assert sha(r4root/'CHECKPOINT.json')==digest
            clock=time.monotonic();model=module.provider_from_manifest(r4root,json.loads((r4root/'CHECKPOINT.json').read_bytes()),receiver['model'],target,receiver['tokenizer']['path'])
            write(out/'LOAD_ACTUAL.json',dict(model_manifest_sha256=digest,provider_source=source,seconds=time.monotonic()-clock,statistics='ORIGINAL_R4_STATISTICS'))
            rows=[]
            for actor,context in [(actors[6],contexts['rows'][6])]:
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
                rows.append(row);write(out/(actor['id']+'.json'),row);print('F5_R4_SHARED_KNOWN_DIAG',actor['id'],metrics['original_envelope']['original_full_H40_pass'],not metrics['jaw']['original_execution_speed_exceeded'],flush=True)
            import resource
            actual=rows[0]
            with np.load(root/'F3_DIAG_R4_01/DIAG06.npz',allow_pickle=False)as f:
                expected=f['physical_H40'];old_normalized=f['normalized']
            from v92_progress_pool_compare import compare
            parity=compare(dict(physical_H40=action,normalized=result['normalized']),dict(physical_H40=expected,normalized=old_normalized))
            memory=jax.devices()[0].memory_stats();rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            resource_pass=memory['peak_bytes_in_use']<20610813132 and rss<20*1024**3
            write(out/'ACTUAL.json',dict(status='R4_SHARED_PROFILE_MEMORY_AND_ORIGINAL_PROVIDER_RESTORE_QUALIFIED'if resource_pass else'R4_SHARED_PROFILE_MEMORY_NEGATIVE',
                row=actual,resource_pass=resource_pass,historical_same_input_parity=parity,
                historical_numeric_difference_not_erased=True,
                original_private_provider_and_highest_sampler_unchanged=True,
                actual_peak_RSS_bytes=rss,device_memory=memory,model_calls=1,
                source_SHA256=sha(Path(__file__)),optimizer_updates=0,physics_ticks=0,
                not_a_task_result_or_full24_qualification=True))
            assert resource_pass
        except BaseException as exc:
            write(out/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),ledger=str(out/'MODEL_CALLS.jsonl'),do_not_repeat_unknown=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
