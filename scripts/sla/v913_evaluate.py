"""Actual 136-row fixed R1 calls, with full-composite slots replacing heads."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v911_study import write


def events(root):
    p=root/'V913/COMPONENT_CALLS.jsonl'
    return [json.loads(x)for x in p.read_text().splitlines()]if p.exists()else[]


def call(root,step,ident,component,operation,*,attempt=1):
    from scripts.pi0292.durable import OwnerLock
    from v96_f7b_provider import append
    path=root/'V913/COMPONENT_CALLS.jsonl';key=dict(role=ROLE,step=step,id=ident,component=component,attempt=attempt)
    with closing(OwnerLock(root/'V913/FIXED_COMPONENT_COUNTER.lock')):
        prior=events(root);same=[x for x in prior if all((x.get(k,1)if k=='attempt'else x.get(k))==v for k,v in key.items())]
        if same:raise PermissionError('KNOWN_OR_UNKNOWN_COMPONENT_NEVER_REPLAYED:'+str(key))
        if attempt!=1:raise PermissionError('TECHNICAL_REPLAY_NEEDS_NEW_EXPLICIT_IDENTITY')
        if sum(x['kind']=='START' and x['role']==ROLE for x in prior)>=432:raise PermissionError('V913_ROLE432_LIMIT')
        if sum(x['kind']=='START' for x in prior)>=3104:raise PermissionError('V913_TOTAL_NEW_FIXED3104_LIMIT')
        append(path,dict(kind='START',**key))
    result=operation()
    def settle(value):
        if hasattr(value,'block_until_ready'):value.block_until_ready()
        elif isinstance(value,dict):
            for v in value.values():settle(v)
        elif isinstance(value,(tuple,list)):
            for v in value:settle(v)
    settle(result)
    append(path,dict(kind='COMPLETE',**key));return result


def core_binding(root):return read(root/'V912/PREPARED_01/CORE_BINDING.json')


def restore_cpu(root,step):
    import jax
    jax.config.update('jax_enable_x64',True);assert jax.default_backend()=='cpu'
    from v97_f9_pair_train import restore,fingerprint
    s=root/'V913/STATES_FIRST4_01';binding=sha(s/'HOPPER_BINDING.json')
    (p,o),actual=restore(s/ROLE/f'STEP{step:04d}',binding,ROLE,'FORMAL');assert actual==step
    out=root/f'V913/EVAL/{ROLE}/STEP{step:04d}';out.parent.mkdir(mode=0o700,parents=True,exist_ok=True);assert not out.exists();out.mkdir(mode=0o700)
    write(out/'RESTORE_ACTUAL.json',dict(step=step,complete_SHA256=sha(s/ROLE/f'STEP{step:04d}/COMPLETE.json'),
        full_head_Adam_LR_count_restored=True,full_state_fingerprint=fingerprint((p,o)),
        binding_SHA256=binding,CPU=True,optimizer_updates=0))
    with(out/'PARAMETERS.npz').open('xb')as f:np.savez(f,**{k:np.asarray(v)for k,v in p.items()})
    return p,out


def cached(root,step):
    import jax
    from v97_pose_math import head_logits
    from v913_head_math import decode as motion_decode
    decode=lambda base,z:motion_decode(base,z,METHOD['representation'])
    params,out=restore_cpu(root,step);b=core_binding(root);roster=read(pinned(b['evaluation_roster']))
    full={r['id']for r in roster['full_checks']if r['step']==step}
    with np.load(pinned(b['evaluation_cache']))as f:a={k:f[k].copy()for k in f.files}
    for i,r in enumerate(roster['rows']):
        if r['id']in full:continue
        z=np.asarray(call(root,step,r['id'],'MOTION_HEAD',lambda:head_logits(params,jax.device_put(a['x'][i:i+1]))))[0]
        value=decode(a['base'][i],z);p=out/(r['id']+'.npz')
        with p.open('xb')as f:np.savez_compressed(f,physical_H40=value,base_B0=a['base'][i],logits=z,
            normalized=a['normalized'][i],x=a['x'][i])
        assert np.array_equal(value[:,9],a['base'][i,:,9])
    write(out/'CACHED_HEAD_ACTUAL.json',dict(step=step,head_calls=136-len(full),full_slots_skipped=sorted(full),
        no_SLA_calls_here=True,no_optimizer_or_physics=True))
    print('R1_CACHED_HEADS_COMPLETE',step,136-len(full),flush=True)


def full(root,step):
    import jax
    assert jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
    from flax import nnx
    from openpi.models import pi0
    from v91_sla_single_task import config
    from v92_provider import Provider,actor_observation
    from f6_gripper_head import features,make_prefix_extractor
    from f6_head_train import restore
    import f7_bounded_decoder as jaw
    from v97_pose_math import head_logits
    from v913_head_math import decode as motion_decode
    decode=lambda base,z:motion_decode(base,z,METHOD['representation'])
    from v92_diag_eval import GPU,LOCK
    from m38_gpu_preflight_v1 import check_gpu
    from scripts.pi0292.durable import OwnerLock
    b=core_binding(root);roster=read(pinned(b['evaluation_roster']));out=root/f'V913/EVAL/{ROLE}/STEP{step:04d}'
    assert read(out/'RESTORE_ACTUAL.json')['step']==step
    with np.load(out/'PARAMETERS.npz')as f:params={k:jax.device_put(f[k])for k in f.files}
    behavior=b['actual_Core_behavior'];checkpoint=pinned(behavior['Control_inference']).parent
    with closing(OwnerLock(LOCK)):
        resource=check_gpu(GPU,25763516416,36*1024**3)
        assets=root/'F0/PACKAGE';t=read(checkpoint/'TRANSFER_ACTUAL.json')
        model=Provider(checkpoint,inference_sha256=t['inference_sha256'],statistics=assets/'STATISTICS.json',
            statistics_sha256=sha(assets/'STATISTICS.json'),tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
        box={}
        def shape(key):
            m=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(m);box['graph']=g;return s
        jax.eval_shape(shape,jax.random.PRNGKey(529910));prefix=make_prefix_extractor(box['graph'])
        binding=pinned(behavior['head_binding']);(jawparams,_),s=restore(binding.parent/'STEP0250',sha(binding));assert s==250
        assert sha(Path(jaw.__file__))==behavior['decoder_SHA256']
        with np.load(pinned(b['evaluation_cache']))as f:old={k:f[k].copy()for k in f.files}
        results=[];repair=read(root/'V912/RGB256_REPAIR_ACTUAL.json')if(root/'V912/RGB256_REPAIR_ACTUAL.json').exists()else None
        for spec in roster['full_checks']:
            if spec['step']!=step:continue
            i=next(i for i,r in enumerate(roster['rows'])if r['id']==spec['id']);r=roster['rows'][i]
            p=out/(r['id']+'.npz');assert not p.exists()
            packet=repair['original_packet_overrides'].get(r['id'],r['packet'])if repair else r['packet']
            with np.load(pinned(packet))as f:v={k:f[k].copy()for k in f.files}
            assert all(v[k].shape==(256,256,3)and v[k].dtype==np.uint8 for k in ['body_rgb','wrist_rgb'])
            base_attempt=1
            generated=call(root,step,r['id'],'BASE_CONTROL250',lambda:model.predict(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],r['prompt'],
                v['T_policy_from_mount'],noise_id=r['actual_noise_key']-2026111200,previous_reference=r['previous_reference']),attempt=base_attempt)
            obs,_=actor_observation(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],r['prompt'],v['T_policy_from_mount'],model.statistics,model.tokenizer,model.resize)
            h=np.asarray(call(root,step,r['id'],'PREFIX_CONTROL250',lambda:prefix(model.active,model.frozen,obs)))
            x=np.array(features(h,generated['normalized'],obs.state[...,:7],np.zeros((1,1),np.float32)),copy=True)
            x[:,-1]=np.float32((r['previous_reference']['width_m']-.022)/.020)
            zj=np.asarray(call(root,step,r['id'],'F7B_JAW',lambda:jaw.head_logits(jawparams,x)))
            B=jaw.numpy_decode(generated['physical_H40'][None],np.array([r['previous_reference']['width_m']]),zj)['physical_H40'][0]
            z=np.asarray(call(root,step,r['id'],'MOTION_HEAD',lambda:head_logits(params,x)))[0];value=decode(B,z)
            with p.open('xb')as f:np.savez_compressed(f,physical_H40=value,base_B0=B,logits=z,normalized=generated['normalized'],x=x[0])
            results.append(dict(id=r['id'],components=4,R1_call_replaces_ordinary_slot=True,
                actual_noise_key=r['actual_noise_key'],actual_noise_SHA256=generated['actual_noise_sha256'],
                raw_jaw_bitwise=bool(np.array_equal(value[:,9],B[:,9])),zero_R1_bitwise=bool(np.array_equal(value,B))if step==0 else None,
                regenerated_features_exact_cached=bool(np.array_equal(x[0],old['x'][i])),
                regenerated_features_max_abs_difference=float(np.abs(x[0]-old['x'][i]).max()),
                regenerated_B0_exact_cached=bool(np.array_equal(B,old['base'][i])),
                output_SHA256=sha(p)))
        write(out/'FULL_COMPOSITE_ACTUAL.json',dict(step=step,rows=results,full_requests=len(results),
            extra_frozen_components=3*len(results),R1_calls_in136=True,resource=resource,
            no_independent_second_R1_recompute=True,no_optimizer_or_physics=True))
        print('R1_FULL_COMPOSITES_COMPLETE',step,len(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('role');p.add_argument('step',type=int,choices=[0,100,250]);p.add_argument('mode',choices=['cached','full']);a=p.parse_args()
    ROLE=a.role
    METHOD=next(m for m in read(a.root/'V913/STATES_FIRST4_01/HOPPER_BINDING.json')['methods']if m['id']==ROLE)
    assert not METHOD['base6'], 'BASE6_HAS_SEPARATE_QUALIFIED_PORT'
    (cached if a.mode=='cached'else full)(a.root,a.step)
