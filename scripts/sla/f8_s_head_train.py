"""F8-S real H200 qualification4 then fresh smooth-decoder head250, same F7-B samples/loss."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as f: json.dump(value, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())


def append(path, value):
    with path.open('a') as f: f.write(json.dumps(value) + '\n'); f.flush(); os.fsync(f.fileno())


def fingerprint(tree):
    import jax
    h=hashlib.sha256()
    for x in jax.tree.leaves(tree):
        a=np.asarray(x);h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def save(path, state, step, binding):
    import jax
    path.mkdir(mode=0o700)
    leaves, tree=jax.tree.flatten(state)
    with(path/'state.npz').open('xb')as f:np.savez(f,**{f'a{i}':np.asarray(x)for i,x in enumerate(leaves)})
    with(path/'tree.pkl').open('xb')as f:pickle.dump(tree,f)
    write(path/'COMPLETE.json',dict(step=step,binding_SHA256=binding,files={n:sha(path/n)for n in['state.npz','tree.pkl']},state_fingerprint=fingerprint(state),only_head_and_Adam=True,no_SLA_arrays=True))


def restore(path,binding):
    import jax
    spec=json.loads((path/'COMPLETE.json').read_bytes());assert spec['binding_SHA256']==binding
    for n,h in spec['files'].items():assert sha(path/n)==h
    with(path/'tree.pkl').open('rb')as f:tree=pickle.load(f)
    with np.load(path/'state.npz',allow_pickle=False)as f:state=jax.tree.unflatten(tree,[jax.device_put(f[f'a{i}'])for i in range(len(f.files))])
    assert fingerprint(state)==spec['state_fingerprint']
    return state,spec['step']


def run(root,out,mode):
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    import optax
    import f7_bounded_decoder as head
    import f6_gripper_head as original_f6
    assert jax.default_backend()=='gpu'and len(jax.devices())==1 and'H200'in jax.devices()[0].device_kind
    binding=json.loads((out/'BINDING.json').read_bytes());bind=sha(out/'BINDING.json')
    assert sha(Path(head.__file__))==binding['decoder_source_SHA256']and sha(Path(__file__))==binding['worker_SHA256']
    assert sha(Path(original_f6.__file__))==binding['original_f6_head_SHA256']
    assert binding['formal_updates_max']==250 and binding['engineering_updates_max']==4
    assert binding['only_phi_trainable']and binding['F8_S_authorized']and binding['only_decoder_factor_changed']and binding['Actor_previous_command_visible']
    cache=root/'CACHE.npz';rows_path=root/'ROWS.json';assert sha(cache)==binding['cache_SHA256']and sha(rows_path)==binding['rows_SHA256']
    with np.load(cache,allow_pickle=False)as f:arrays={k:f[k]for k in f.files}
    rows=json.loads(rows_path.read_bytes());assert len(rows)==360 and arrays['x'].shape==(360,2336)
    assert np.count_nonzero(arrays['x'][:,-1])==0
    previous=Path(binding['previous_actual64_path'])
    assert sha(previous)==binding['previous_actual64_SHA256']
    arrays['previous']=np.load(previous,allow_pickle=False)
    assert arrays['previous'].shape==(360,)and arrays['previous'].dtype==np.float64
    arrays['x'][:,-1]=((arrays['previous']-.022)/.020).astype(np.float32)
    oldvisits=Path(binding['F6_actual_VISITS_path'])
    assert sha(oldvisits)==binding['F6_actual_VISITS_SHA256']
    oldbatch={r['step']:r['indices']for r in map(json.loads,oldvisits.read_text().splitlines())if r['role']=='FORMAL'}
    assert len(oldbatch)==250
    choices={(g,f):np.asarray([i for i,r in enumerate(rows)if r['head_train']and r['group']==g and r['family']==f])
        for g in('APPROACH_DESCEND','CLOSE','LIFT','HOLD')for f in('F1','F2')}
    assert all(len(x)>=8 for x in choices.values())
    def batch(step):
        rng=np.random.default_rng(530610+step)
        indices=np.concatenate([rng.choice(x,8,replace=False)for x in choices.values()])
        assert len(indices)==64 and all(rows[i]['head_train']for i in indices)
        assert indices.tolist()==oldbatch[step]
        data=tuple(jax.device_put(arrays[n][indices].astype(np.float32)if n in('x','teacher')else arrays[n][indices])for n in('x','base','teacher','mask','previous'))
        return data,indices.tolist()
    def rate(count):
        t=jnp.asarray(count+1,jnp.float32);f=jnp.float32
        return jnp.where(t<=f(20),f(.001)*t/f(20),f(.0001)+f(.00045)*(f(1)+jnp.cos(f(np.pi)*(t-f(20))/f(230))))
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(rate,b1=.9,b2=.999,eps=1e-8,weight_decay=0.))
    def update(p,o,data):
        value,g=jax.value_and_grad(head.loss)(p,*data)
        norm=optax.global_norm(g);changes,o=tx.update(g,o,p);p=optax.apply_updates(p,changes)
        finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))for x in jax.tree.leaves((p,o,g,value))]))
        return p,o,value,norm,finite
    update=jax.jit(update,donate_argnums=(0,1))
    def fresh():
        p=head.initialize_like_f6(jax.random.PRNGKey(530610));assert sum(x.size for x in jax.tree.leaves(p))==320808
        assert np.count_nonzero(np.asarray(p['w3']))==np.count_nonzero(np.asarray(p['b3']))==0
        assert all(str(x.dtype)=='float32'for x in jax.tree.leaves(p))
        assert fingerprint(p)==binding['F6_same_GPU_initial_parameter_fingerprint']
        return p,tx.init(p)
    def apply(p,o,step,role):
        data,indices=batch(step);append(out/'VISITS.jsonl',dict(role=role,step=step,indices=indices))
        append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',role=role,step=step))
        start=time.monotonic();p,o,value,norm,finite=update(p,o,data);jax.block_until_ready((p,o,value,norm,finite))
        result=dict(kind='COMPLETE',role=role,step=step,loss=float(value),gradient_norm=float(norm),finite=bool(finite),seconds=time.monotonic()-start)
        append(out/'OPTIMIZER_INVOCATIONS.jsonl',result);assert result['finite']
        assert all(str(x.dtype)=='float32'for x in jax.tree.leaves(p))
        print('F8S_REAL_UPDATE',json.dumps(result),flush=True)
        return p,o,result
    if mode=='qualify':
        write(out/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],device=jax.devices()[0].device_kind,only_head=True,parameters=320808))
        p,o=fresh();write(out/'INITIAL.json',dict(parameters=fingerprint(p)))
        p,o,_=apply(p,o,0,'ENGINEERING');p,o,_=apply(p,o,1,'ENGINEERING')
        save(out/'QUAL_STEP0002',(p,o),2,bind)
        p,o,m=apply(p,o,2,'ENGINEERING_REFERENCE')
        save(out/'QUAL_REFERENCE0003',(p,o),3,bind)
        write(out/'QUAL_NEXT.json',dict(loss=m['loss'],next_state=fingerprint((p,o))))
        os.execv(sys.executable,[sys.executable,'-Bu',__file__,str(root),str(out),'cold'])
    elif mode=='cold':
        (p,o),step=restore(out/'QUAL_STEP0002',bind);assert step==2
        p,o,m=apply(p,o,2,'ENGINEERING_COLD_NEXT')
        expected=json.loads((out/'QUAL_NEXT.json').read_bytes())
        assert abs(m['loss']-expected['loss'])<1e-5
        write(out/'QUALIFICATION.json',dict(status='F8S_ACTUAL_H200_HEAD_ONLY4_AND_FULL_COLD_RESTORE_PASS',actual_engineering_updates=4,
            actual_restored_state_exact=True,next_state_exact=fingerprint((p,o))==expected['next_state'],
            next_loss_abs_difference=abs(m['loss']-expected['loss']),all_finite=True,cache_SHA256=sha(cache),
            parameters=320808,base_or_Control_optimizer_loaded=False,formal_updates=0))
        os.execv(sys.executable,[sys.executable,'-Bu',__file__,str(root),str(out),'formal'])
    elif mode=='formal':
        q=json.loads((out/'QUALIFICATION.json').read_bytes());assert q['actual_engineering_updates']==4 and q['actual_restored_state_exact']and q['all_finite']
        p,o=fresh();assert fingerprint(p)==json.loads((out/'INITIAL.json').read_bytes())['parameters']
        save(out/'STEP0000',(p,o),0,bind);start=time.monotonic()
        for step in range(250):
            p,o,_=apply(p,o,step,'FORMAL')
            if step+1 in(25,50,100,250):save(out/f'STEP{step+1:04d}',(p,o),step+1,bind)
        write(out/'TERMINAL.json',dict(status='F8_S250_HEAD_ONLY_COMPLETE_EVALUATION_PENDING',job=os.environ['PBS_JOBID'],
            actual_formal_updates=250,actual_engineering_updates=4,parameters=320808,FM_visits=0,head_training_visits=16000,
            cold_qualification=q,full_checkpoints=[0,25,50,100,250],seconds=time.monotonic()-start,
            fresh_zero_head_new_Adam=True,Control_arrays_and_Adam_not_loaded=True,F7_B_not_retrained=True,no_automatic_continuation=True))
    else:raise ValueError(mode)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('mode',choices=['qualify','cold','formal'])
    a=p.parse_args()
    try:run(a.root,a.out,a.mode)
    except BaseException as exc:
        if not(a.out/'FAILURE.json').exists():write(a.out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),unknown_START_retained=True,no_auto_retry=True))
        raise
