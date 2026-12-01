"""One predeclared composite resource probe; never starts or qualifies a World."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from v97_f9_dataset_contract import read, sha, pinned
from v911_study import write


ROLE = 'DIAG_RESOURCE_COMPOSITE_60_01'


def run(root, fraction='.60'):
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_diag_eval import GPU, LOCK
    import v913_evaluate as counter
    assert fraction in ('.60','.50')
    out = root/('V914/SHARED_COMPOSITE_PROBE_01' if fraction=='.60' else 'V914/SHARED_COMPOSITE_PROBE_50_01')
    scope = read(out/('RESOURCE_ADMISSION_ADDENDUM.json' if fraction=='.60' else 'PRESPEC.json'))
    if 'original_unstarted_prespec' in scope:pinned(scope['original_unstarted_prespec'])
    assert scope['source_SHA256'] == sha(Path(__file__))
    assert scope['components_max'] == 3 and scope['physics_ticks_max'] == 0
    assert scope['optimizer_updates_max'] == 0 and scope['resource_profile_only']
    assert os.getuid() == 2009
    assert os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] == fraction
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'
    assert not (out/'STARTED.json').exists()
    counter.ROLE = ROLE if fraction=='.60' else 'DIAG_RESOURCE_COMPOSITE_50_01'
    prior = counter.events(root)
    assert sum(x['kind']=='START' and x['role'].startswith('DIAG_') for x in prior)+3 <= 512
    assert sum(x['kind']=='START' for x in prior)+3 <= 3104
    request = read(pinned(scope['request']))
    assert sha(pinned(scope['input'])) == request['input']['sha256']
    for value in scope['behavior'].values():
        if isinstance(value,dict) and set(value)=={'path','sha256'}:pinned(value)
    old = pinned(scope['old_output'])
    old_memory = read(pinned(scope['original_memory_proof']))
    assert old_memory['device_memory']['peak_bytes_in_use'] < 15*1024**3
    if fraction=='.60':
        # Existing cold-pool policy: measured live base peak plus a 1 GiB
        # prefix/head reserve rounded upward, and original check_gpu headroom.
        assert old_memory['device_memory']['peak_bytes_in_use']+1024**3 < 15*1024**3
        assert scope['allocator_admission_bytes']==15*1024**3
    else:
        # The smaller pool admits its entire maximum, not just live tensors.
        assert scope['allocator_admission_bytes']==17175674880
    with closing(OwnerLock(LOCK)):
        admission = check_gpu(GPU, scope['allocator_admission_bytes'], 32*1024**3)
        write(out/'STARTED.json',dict(epoch=time.time(),pid=os.getpid(),admission=admission,
              source_SHA256=sha(Path(__file__)),no_World_or_physics=True))
        start = time.monotonic()
        try:
            import jax
            from flax import nnx
            from openpi.models import pi0
            from v91_sla_single_task import config
            import v92_provider
            from v92_provider import Provider, actor_observation
            from f6_gripper_head import make_prefix_extractor, features
            from f6_head_train import restore
            import f7_bounded_decoder as jaw
            assert jax.default_backend() == 'gpu' and not jax.config.jax_enable_x64
            assert sha(Path(v92_provider.__file__)) == scope['provider_SHA256']
            behavior = scope['behavior']
            assert sha(Path(jaw.__file__)) == behavior['decoder_SHA256']
            checkpoint = pinned(behavior['Control_inference']).parent
            assets = root/'F0/PACKAGE'
            transfer = read(checkpoint/'TRANSFER_ACTUAL.json')
            model = Provider(checkpoint,inference_sha256=transfer['inference_sha256'],
                statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
                tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
            graph={}
            def shape(key):
                m=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(m);graph['value']=g;return s
            jax.eval_shape(shape,jax.random.PRNGKey(529910))
            prefix=make_prefix_extractor(graph['value'])
            binding=pinned(behavior['head_binding'])
            (params,_),step=restore(binding.parent/'STEP0250',sha(binding));assert step==250
            with np.load(pinned(scope['input'])) as f:v={k:f[k].copy() for k in f.files}
            generated=counter.call(root,0,'D0_B0_QUERY49','BASE_CONTROL250',lambda:model.predict(
                v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],request['language'],v['T_policy_from_mount'],
                noise_id=request['noise_id']-2026111200,previous_reference=request['previous_reference']))
            assert generated['actual_noise_sha256']==scope['actual_noise_SHA256']
            obs,_=actor_observation(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],request['language'],
                v['T_policy_from_mount'],model.statistics,model.tokenizer,model.resize)
            h=np.asarray(counter.call(root,0,'D0_B0_QUERY49','PREFIX_CONTROL250',lambda:prefix(model.active,model.frozen,obs)))
            assert h.shape==(1,2048) and np.isfinite(h).all()
            x=np.array(features(h,generated['normalized'],obs.state[...,:7],np.zeros((1,1),np.float32)),copy=True)
            previous=request['previous_reference']['width_m']
            x[:,-1]=np.float32((previous-.022)/.020)
            logits=np.asarray(counter.call(root,0,'D0_B0_QUERY49','F7B_JAW',lambda:jaw.head_logits(params,x)))
            physical=jaw.numpy_decode(generated['physical_H40'][None],np.array([previous],np.float64),logits)['physical_H40'][0]
            assert np.array_equal(physical[:,:9],generated['physical_H40'][:,:9]) and np.isfinite(physical).all()
            with (out/'OUTPUT.npz').open('xb') as f:np.savez_compressed(f,physical_H40=physical,
                normalized=generated['normalized'],prefix=h,features=x,logits=logits,raw=generated['physical_H40'])
            with np.load(old) as f:expected=f['physical_H40'];normalized=f['normalized']
            from scipy.spatial.transform import Rotation
            from scripts.pi0292.eval_contract import matrix10
            a,b=matrix10(physical),matrix10(expected)
            tcp=float(np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1).max())
            angle=float(np.rad2deg(Rotation.from_matrix(a[:,:3,:3]@np.swapaxes(b[:,:3,:3],-1,-2)).magnitude()).max())
            jaw_delta=float((.040*np.abs(physical[:,9]-expected[:,9])).max())
            memory=jax.devices()[0].memory_stats();rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            parity=tcp<=.0001 and angle<=.1 and jaw_delta<=.00005
            bounded=rss<20*1024**3 and memory['peak_bytes_in_use']<scope['allocator_admission_bytes']
            pool_bounded=memory['peak_pool_bytes']<scope['allocator_admission_bytes']
            write(out/'ACTUAL.json',dict(status='COMPOSITE_SHARED_RESOURCE_DIAGNOSTIC_TERMINAL',
                measured_memory_bound_pass=bounded,allocator_pool_bound_pass=pool_bounded,
                allocator_fraction=float(fraction),known_one_input_physical_parity=parity,
                TCP_max_m=tcp,SO3_max_deg=angle,jaw_max_m=jaw_delta,
                normalized_max_abs=float(np.abs(generated['normalized']-normalized).max()),
                normalized_bitwise=bool(np.array_equal(generated['normalized'],normalized)),
                actual_noise_SHA256=generated['actual_noise_sha256'],original_noise_exact=True,
                device_memory=memory,process_peak_RSS_bytes=rss,seconds=time.monotonic()-start,
                components_START=3,components_COMPLETE=3,physics_ticks=0,optimizer_updates=0,
                output_SHA256=sha(out/'OUTPUT.npz'),source_SHA256=sha(Path(__file__)),
                old_plain_Control_negative_preserved=True,no_all_inputs_equivalence_claim=True,
                physical_stage_admitted=False,original_waiter_and_physical_guards_unchanged=True))
        except BaseException as error:
            write(out/'FAILURE.json',dict(type=type(error).__name__,error=str(error),epoch=time.time(),
                preserve_actual_component_START=True,no_automatic_retry=True,physics_ticks=0))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--fraction',choices=['.60','.50'],default='.60');run(**vars(p.parse_args()))
