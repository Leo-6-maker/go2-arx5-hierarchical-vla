"""Four prelocked actors per cold process; base, prefix and head charged separately."""
import argparse, hashlib, json, os, time
from pathlib import Path
from contextlib import closing
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import LOCK,GPU,append


def run(root,repeat):
    import jax
    from flax import nnx
    from openpi.models import pi0
    from v91_sla_single_task import config
    from v92_provider import Provider,actor_observation
    from v92_shared_resource import check
    from scripts.pi0292.durable import OwnerLock
    from f6_head_train import restore
    from f6_gripper_head import features,make_prefix_extractor
    import f7_bounded_decoder as head
    assert repeat in [1,2] and jax.default_backend()=='gpu'
    scope=root/'V93/D8';states=scope/'HEAD_STATES_01';out=scope/f'END_TO_END_{repeat:02d}'
    assert not out.exists()
    binding=json.loads((states/'BINDING.json').read_bytes())
    assert sha(Path(head.__file__))==binding['decoder_source_SHA256']
    allocation=json.loads((scope/'D8_USER_ALLOCATION_ACTUAL.json').read_bytes())
    assert allocation['offline_components_max']==420 and allocation['planned_components']==418
    before=0
    paths=[root/'V93/D8_CACHE_01/COMPONENT_CALLS.jsonl',root/'V93/D8_CACHE_02/COMPONENT_CALLS.jsonl']
    paths += [scope/n/'COMPONENT_CALLS.jsonl'for n in ['HEAD_EVAL_OLD_01','HEAD_EVAL_ADDED_01','END_TO_END_01']]
    for path in paths:
        if path.exists():before+=sum(json.loads(x)['kind']=='START'for x in path.read_text().splitlines())
    expected_calls=12 if repeat==1 else 9
    assert before+expected_calls<=420
    if repeat==1:assert before==397
    else:assert before==409 and json.loads((scope/'END_TO_END_01/ACTUAL.json').read_bytes())['component_COMPLETE']==12
    evaluations=json.loads((scope/'HEAD_EVAL_ADDED_01/ACTUAL.json').read_bytes())['results']
    selected_step=next((n for n in [100,250]if evaluations[str(n)]['all_original_and_new_necessary_pass']),250)
    folder=root/'F3_DIAG24_PACKETS'
    actors={a['id']:a for a in json.loads((folder/'ACTOR_MANIFEST.json').read_bytes())['packets']}
    selected=['DIAG00','DIAG06','DIAG12','DIAG18']if repeat==1 else['DIAG00','DIAG06','DIAG12']
    rows=json.loads((root/'V93/D8_INPUTS_01/ROWS.json').read_bytes());index={r['actor_id']:i for i,r in enumerate(rows)}
    with np.load(root/'V93/D8_INPUTS_01/CACHE.npz',allow_pickle=False)as f:cached={k:f[k]for k in f.files}
    with closing(OwnerLock(LOCK)):
        resource=check(root,GPU,Path(__import__('v92_provider').__file__))
        out.mkdir(mode=0o700);write(out/'INTENT.json',dict(actors=selected,repeat=repeat,head_step=selected_step,
            maximum_component_calls=expected_calls,original_D8_prevalidation_rejection_retained=True,resources=resource,checkpoint_binding_SHA256=sha(states/'BINDING.json')))
        checkpoint=root/'F4_CONTROL_STEP0250_STAGING';assets=root/'F0/PACKAGE'
        assert sha(checkpoint/'SOURCE_COMPLETE.json')=='1dee5c67ae7733517464279ba3e0e86cfd281fa49663b0bf0ae5a4cdeda46f48'
        t=json.loads((checkpoint/'TRANSFER_ACTUAL.json').read_bytes());clock=time.monotonic()
        model=Provider(checkpoint,inference_sha256=t['inference_sha256'],statistics=assets/'STATISTICS.json',
            statistics_sha256=sha(assets/'STATISTICS.json'),tokenizer=assets/'tokenizer.model',
            tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
        box={}
        def shape(key):
            policy=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(policy);box['graph']=g;return s
        jax.eval_shape(shape,jax.random.PRNGKey(529910));prefix=make_prefix_extractor(box['graph'])
        (parameters,_),step=restore(states/f'STEP{selected_step:04d}',sha(states/'BINDING.json'));assert step==selected_step
        write(out/'LOAD_ACTUAL.json',dict(provider=model.identity,head_full_restore=True,load_seconds=time.monotonic()-clock))
        results=[]
        for name in selected:
            actor=actors[name];p=folder/actor['file'];assert sha(p)==actor['sha256']
            with np.load(p,allow_pickle=False)as f:v={k:f[k]for k in f.files}
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='BASE',id=name))
            generated=model.predict(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],actor['prompt'],v['T_policy_from_mount'],
                noise_id=actor['noise_id'],previous_reference=actor['previous_reference'])
            base=generated['physical_H40'];normalized=generated['normalized']
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='BASE',id=name,noise_SHA256=generated['actual_noise_sha256']))
            from openpi_client.image_tools import resize_with_pad
            observation,_=actor_observation(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],actor['prompt'],v['T_policy_from_mount'],
                model.statistics,model.tokenizer,resize_with_pad)
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='PREFIX',id=name))
            h=np.asarray(prefix(model.active,model.frozen,observation));assert h.shape==(1,2048)and np.isfinite(h).all()
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='PREFIX',id=name))
            normalized=np.asarray(normalized)
            if normalized.shape==(40,32):normalized=normalized[None]
            x=np.array(features(h,normalized,observation.state[...,:7],np.zeros((1,1),np.float32)),copy=True)
            x[:,-1]=np.float32((actor['previous_reference']['width_m']-.022)/.020)
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='HEAD',id=name))
            logits=np.asarray(head.head_logits(parameters,x))
            decoded=head.numpy_decode(base[None],np.array([actor['previous_reference']['width_m']],np.float64),logits)
            output=decoded['physical_H40'][0]
            with(out/(name+'.npz')).open('xb')as f:np.savez(f,physical_H40=output,base=base,x=x,logits=logits)
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='HEAD',id=name))
            assert np.array_equal(output[:,:9],base[:,:9])and np.isfinite(output).all()
            i=index[name]
            result=dict(id=name,nonjaw_bitwise_exact=True,base_exact_archived_cache=bool(np.array_equal(base,cached['base'][i])),
                feature_noncommand_max_abs_diff_cache=float(np.max(abs(x[0,:-1]-cached['x'][i,:-1]))),actual_command_feature=float(x[0,-1]),
                physical_output_SHA256=hashlib.sha256(output.tobytes()).hexdigest(),
                actual_noise_SHA256=generated['actual_noise_sha256'])
            results.append(result);write(out/(name+'.json'),result)
        calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        assert sum(x['kind']=='START'for x in calls)==sum(x['kind']=='COMPLETE'for x in calls)==expected_calls
        write(out/'ACTUAL.json',dict(status='D8_PRELOCKED_SEVEN_LIVE_COLD_CHECKS_COMPLETE_NOT_NATIVE',repeat=repeat,
            rows=results,component_START=expected_calls,component_COMPLETE=expected_calls,prevalidation_rejection_in_role_total_retained=True,head_step=selected_step,physics_ticks=0,optimizer_updates=0))
        print(json.dumps(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('repeat',type=int);a=p.parse_args();run(a.root,a.repeat)
