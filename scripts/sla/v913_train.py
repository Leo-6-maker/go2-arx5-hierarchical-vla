"""One registered role: actual GPU qual2, fresh100, exact gated continuation."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from v913_contract import load,sha,read,DEADLINE
from v97_f9_pair_train import fingerprint,save,restore,start_once,started_updates,write,append


def run(binding,out,role,mode):
    b,m,a,rows,visits=load(binding,role);bind=sha(binding);job=os.environ.get('PBS_JOBID')
    if not job:raise PermissionError('ACTUAL_PBS_REQUIRED')
    if time.time()>DEADLINE-120:raise TimeoutError('ORIGINAL_DEADLINE_WITH_EXIT_RESERVE')
    if mode=='continue250':
        gate=read(Path(b['gate100_paths'][role]))
        if not(gate['actual_gate_passed']and gate['binding_SHA256']==bind and gate['checkpoint100_SHA256']==sha(out/'STEP0100/COMPLETE.json')):
            raise PermissionError('ACTUAL_MATCHED_CORE100_GATE_REQUIRED_BEFORE_GPU_IMPORT')
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    import optax
    import v97_pose_math as shared
    import v913_head_math as math
    if jax.default_backend()!='gpu'or len(jax.local_devices())!=1 or'H200'not in jax.local_devices()[0].device_kind:
        raise PermissionError('REAL_SINGLE_H200_REQUIRED')
    if mode=='qual':
        if out.exists():raise PermissionError('EXISTING_OR_UNKNOWN_ROLE_NOT_RECREATED')
        out.mkdir(mode=0o700)
        write(out/'GPU_STARTED.json',dict(job=job,role=role,binding_SHA256=bind,device=jax.local_devices()[0].device_kind,
              no_SLA_Control_F7B_or_old_Adam_loaded=True,method=m))
    else:
        identity=read(out/'GPU_STARTED.json');assert identity['binding_SHA256']==bind and identity['role']==role
        if mode!='continue250':assert identity['job']==job
    inv=out/'OPTIMIZER_INVOCATIONS.jsonl';seen=started_updates(inv)
    def rate(count):
        t=j.asarray(count+1,j.float32)
        return j.where(t<=20,j.float32(.001)*t/j.float32(20),
            j.float32(.0001)+j.float32(.00045)*(1+j.cos(j.float32(np.pi)*(t-20)/j.float32(230))))
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(rate,b1=.9,b2=.999,eps=1e-8,weight_decay=0.))
    def fresh():
        p=math.initialize(jax.random.PRNGKey(m['init_seed']),m['base6']);return p,tx.init(p)
    def objective(p,data):return math.loss(p,*data,representation=m['representation'],retention=m['retention_lambda'])
    def update(p,o,data):
        value,g=jax.value_and_grad(objective)(p,data);norm=optax.global_norm(g)
        jawgrad=j.max(j.abs(g['w3'].reshape(256,40,7)[...,6]))+j.max(j.abs(g['b3'].reshape(40,7)[...,6]))
        changes,o=tx.update(g,o,p);p=optax.apply_updates(p,changes)
        finite=j.all(j.stack([j.all(j.isfinite(x))for x in jax.tree.leaves((p,o,g,value))]))
        return p,o,value,norm,finite,jawgrad
    update=jax.jit(update,donate_argnums=(0,1))
    def apply(p,o,step,kind):
        if time.time()>DEADLINE-60:raise TimeoutError('SAVE_RESERVE')
        indices=visits[step];data=tuple(jax.device_put(a[n][indices])for n in math.FIELDS)
        append(out/'VISITS.jsonl',dict(role=role,step=step,kind=kind,indices=indices.tolist(),old=48,new_genuine=16))
        start_once(inv,seen,role,step,kind);t=time.monotonic()
        p,o,value,norm,finite,jawgrad=update(p,o,data);jax.block_until_ready((p,o,value,norm,finite,jawgrad))
        r=dict(event='COMPLETE',role=role,step=step,kind=kind,job=job,loss=float(value),gradient_norm=float(norm),
               finite=bool(finite),jaw_output_gradient=float(jawgrad),jaw_output_parameter_activity=math.jaw_parameter_activity(p),
               seconds=time.monotonic()-t)
        append(inv,r)
        if not r['finite']or r['jaw_output_gradient']or r['jaw_output_parameter_activity']:raise FloatingPointError('FINITE_AND_FROZEN_JAW_REQUIRED')
        print('V913_UPDATE',json.dumps(r),flush=True);return p,o
    def next_mode(target):os.execv(sys.executable,[sys.executable,'-Bu',__file__,str(binding),str(out),role,target])
    if mode=='qual':
        p,o=fresh();write(out/'INITIAL.json',dict(parameters=fingerprint(p),optimizer=fingerprint(o),seed=m['init_seed'],
               parameter_count=sum(x.size for x in jax.tree.leaves(p))))
        append(out/'ENGINEERING_COMPONENTS.jsonl',dict(event='START',role=role,component='ZERO_HEAD'))
        z=np.asarray(shared.head_logits(p,jax.device_put(a['x'][visits[0,:1]])));assert not np.count_nonzero(z)
        append(out/'ENGINEERING_COMPONENTS.jsonl',dict(event='COMPLETE',role=role,component='ZERO_HEAD',exact_zero=True))
        p,o=apply(p,o,0,'ENGINEERING');save(out/'QUAL_STEP0001',(p,o),1,bind,role,'ENGINEERING');next_mode('qualcold')
    elif mode=='qualcold':
        (p,o),s=restore(out/'QUAL_STEP0001',bind,role,'ENGINEERING');assert s==1
        p,o=apply(p,o,1,'ENGINEERING_COLD_NEXT');save(out/'QUAL_STEP0002',(p,o),2,bind,role,'ENGINEERING')
        write(out/'QUALIFICATION_ACTUAL.json',dict(passed=True,actual_updates=2,cold_full_restore=True,
              all_finite_and_jaw_zero=True,job=job,role=role,formal_inherits_engineering=False));next_mode('formal100')
    elif mode=='formal100':
        assert read(out/'QUALIFICATION_ACTUAL.json')['passed'];p,o=fresh();initial=read(out/'INITIAL.json')
        assert fingerprint(p)==initial['parameters']and fingerprint(o)==initial['optimizer']
        save(out/'STEP0000',(p,o),0,bind,role,'FORMAL')
        for s in range(100):p,o=apply(p,o,s,'FORMAL')
        save(out/'STEP0100',(p,o),100,bind,role,'FORMAL')
        write(out/'SEGMENT100_TERMINAL_ACTUAL.json',dict(job=job,role=role,formal_updates=100,engineering_updates=2,
              visits=6400,original250_LR=True,status='WAIT_REAL_CORE100_GATE'))
    elif mode=='continue250':
        assert len([k for k in seen if k[2]=='FORMAL'])==100
        (p,o),s=restore(out/'STEP0100',bind,role,'FORMAL');assert s==100
        write(out/'CONTINUATION_ACCEPTED_ACTUAL.json',dict(job=job,exact_full_restore_step=100,exact_next_update=101,LR_not_reset=True))
        for s in range(100,250):p,o=apply(p,o,s,'FORMAL')
        save(out/'STEP0250',(p,o),250,bind,role,'FORMAL')
        write(out/'FORMAL250_TERMINAL_ACTUAL.json',dict(job=job,role=role,formal_updates=250,second_segment_updates=150,
               visits=16000,no_automatic_further_training=True))
    else:raise ValueError(mode)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('binding',type=Path);p.add_argument('out',type=Path);p.add_argument('role');p.add_argument('mode');a=p.parse_args()
    preexisting=a.out.exists()
    try:run(a.binding,a.out,a.role,a.mode)
    except BaseException as e:
        if a.out.exists()and(a.out/'GPU_STARTED.json').exists()and not(a.out/'FAILURE.json').exists()and not(a.mode=='qual'and preexisting):
            s=read(a.out/'GPU_STARTED.json')
            if s['job']==os.environ.get('PBS_JOBID'):write(a.out/'FAILURE.json',dict(type=type(e).__name__,error=str(e),mode=a.mode,unknown_not_replayed=True))
        raise
