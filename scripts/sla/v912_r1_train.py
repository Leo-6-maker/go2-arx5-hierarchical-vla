"""One owner: GPU qual2/cold restore/fresh100; gated exact continuation to250."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from v912_r1_contract import load,sha,read,DEADLINE
from v97_f9_pair_train import fingerprint,save,restore,start_once,started_updates


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def append(p,v):
    with p.open('a')as f:f.write(json.dumps(dict(epoch=time.time(),**v))+'\n');f.flush();os.fsync(f.fileno())


def run(binding_path,out,mode):
    b,a,rows,visits,roster=load(binding_path)
    job=os.environ.get('PBS_JOBID')
    if not job:raise PermissionError('ACTUAL_PBS_REQUIRED')
    if time.time()>DEADLINE-120:raise TimeoutError('ORIGINAL_DEADLINE_WITH_SAVE_RESERVE')
    if mode=='continue250':
        gate=read(Path(b['gate100_path']))
        if not(gate.get('actual_gate_passed')and gate['binding_SHA256']==sha(binding_path)
               and gate['checkpoint100_SHA256']==sha(out/'STEP0100/COMPLETE.json')):
            raise PermissionError('ACTUAL_MATCHED_CORE_GATE100_REQUIRED_BEFORE_GPU_IMPORT')
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    import optax
    import v97_pose_math as shared
    import v912_r1_math as math
    if jax.default_backend()!='gpu'or len(jax.local_devices())!=1 or'H200'not in jax.local_devices()[0].device_kind:
        raise PermissionError('REAL_SINGLE_H200_REQUIRED')
    bind=sha(binding_path)
    if mode=='qual':
        if out.exists():raise PermissionError('UNKNOWN_OR_COMPLETED_RUN_NEVER_RECREATED')
        out.mkdir(mode=0o700)
        write(out/'GPU_STARTED.json',dict(job=job,binding_SHA256=bind,device=jax.local_devices()[0].device_kind,
            head_parameters=736024,formal_max=250,engineering_max=2,no_SLA_Control_F7B_weight_loaded=True))
    else:
        identity=read(out/'GPU_STARTED.json');assert identity['binding_SHA256']==bind
        if mode in ['qualcold','formal100']and identity['job']!=job:raise PermissionError('SAME_FIRST_PBS_REQUIRED')
    inv=out/'OPTIMIZER_INVOCATIONS.jsonl';seen=started_updates(inv)
    def rate(count):
        t=j.asarray(count+1,j.float32)
        return j.where(t<=20,j.float32(.001)*t/j.float32(20),
            j.float32(.0001)+j.float32(.00045)*(1+j.cos(j.float32(np.pi)*(t-20)/j.float32(230))))
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(rate,b1=.9,b2=.999,eps=1e-8,weight_decay=0.))
    def fresh():
        p=shared.initialize_head(jax.random.PRNGKey(539700))
        assert sum(x.size for x in jax.tree.leaves(p))==736024
        assert not np.count_nonzero(np.asarray(p['w3']))and not np.count_nonzero(np.asarray(p['b3']))
        return p,tx.init(p)
    def update(p,o,data):
        value,g=jax.value_and_grad(math.loss)(p,*data);norm=optax.global_norm(g)
        jawgrad=j.max(j.abs(g['w3'].reshape(256,40,7)[...,6]))+j.max(j.abs(g['b3'].reshape(40,7)[...,6]))
        changes,o=tx.update(g,o,p);p=optax.apply_updates(p,changes)
        finite=j.all(j.stack([j.all(j.isfinite(x))for x in jax.tree.leaves((p,o,g,value))]))
        return p,o,value,norm,finite,jawgrad
    update=jax.jit(update,donate_argnums=(0,1))
    def apply(p,o,step,kind):
        if time.time()>DEADLINE-60:raise TimeoutError('NO_PARTIAL_NEXT_UPDATE_AFTER_SAVE_RESERVE')
        indices=visits[step];data=tuple(jax.device_put(a[n][indices])for n in math.FIELDS)
        append(out/'VISITS.jsonl',dict(role='R1',step=step,kind=kind,indices=indices.tolist(),old=48,new_genuine=16))
        start_once(inv,seen,'R1',step,kind);t=time.monotonic()
        p,o,value,norm,finite,jawgrad=update(p,o,data);jax.block_until_ready((p,o,value,norm,finite,jawgrad))
        r=dict(event='COMPLETE',role='R1',step=step,kind=kind,job=job,loss=float(value),gradient_norm=float(norm),finite=bool(finite),
            jaw_output_gradient=float(jawgrad),jaw_output_parameter_activity=math.jaw_parameter_activity(p),seconds=time.monotonic()-t)
        append(inv,r)
        if not r['finite']or r['jaw_output_gradient']!=0 or r['jaw_output_parameter_activity']!=0:
            raise FloatingPointError('R1_FINITE_AND_DISABLED_JAW_CONTRACT')
        if any(str(x.dtype)!='float32'for x in jax.tree.leaves(p)):raise ValueError('R1_PARAMETER_DTYPE_CHANGED')
        print('R1_UPDATE',json.dumps(r),flush=True);return p,o
    def next_mode(m):os.execv(sys.executable,[sys.executable,'-Bu',__file__,str(binding_path),str(out),m])
    if mode=='qual':
        p,o=fresh();write(out/'INITIAL.json',dict(parameter_fingerprint=fingerprint(p),optimizer_fingerprint=fingerprint(o),fresh_seed=539700))
        append(out/'ENGINEERING_COMPONENTS.jsonl',dict(event='START',component='R1_ZERO_PROBE'))
        z=np.asarray(shared.head_logits(p,jax.device_put(a['x'][visits[0,:1]])))
        assert not np.count_nonzero(z)
        append(out/'ENGINEERING_COMPONENTS.jsonl',dict(event='COMPLETE',component='R1_ZERO_PROBE',all_zero=True))
        p,o=apply(p,o,0,'ENGINEERING');save(out/'QUAL_STEP0001',(p,o),1,bind,'R1','ENGINEERING')
        next_mode('qualcold')
    elif mode=='qualcold':
        (p,o),step=restore(out/'QUAL_STEP0001',bind,'R1','ENGINEERING');assert step==1
        before=fingerprint((p,o));p,o=apply(p,o,1,'ENGINEERING_COLD_NEXT')
        save(out/'QUAL_STEP0002',(p,o),2,bind,'R1','ENGINEERING')
        write(out/'R1_QUALIFICATION_ACTUAL.json',dict(actual_updates=2,cold_full_restore=True,full_state_fingerprint_before_second=before,
            resumed_update_finite=True,jaw_gradients_and_output_parameters_exact_zero=True,no_updates_replayed=True,
            formal_inherits_engineering=False,passed=True,job=job))
        next_mode('formal100')
    elif mode=='formal100':
        if not read(out/'R1_QUALIFICATION_ACTUAL.json')['passed']:raise PermissionError('QUALIFICATION_REQUIRED')
        p,o=fresh();initial=read(out/'INITIAL.json')
        assert fingerprint(p)==initial['parameter_fingerprint']and fingerprint(o)==initial['optimizer_fingerprint']
        save(out/'STEP0000',(p,o),0,bind,'R1','FORMAL')
        for step in range(100):p,o=apply(p,o,step,'FORMAL')
        save(out/'STEP0100',(p,o),100,bind,'R1','FORMAL')
        write(out/'SEGMENT100_TERMINAL_ACTUAL.json',dict(job=job,formal_updates=100,engineering_updates=2,
            training_visits=6400,checkpoints=[0,100],status='CORE_INDEPENDENT_GATE_REQUIRED_BEFORE_101',
            no_automatic_250=True,original250_LR_schedule_retained=True))
    elif mode=='continue250':
        gate=read(Path(b['gate100_path']))
        if not(gate.get('actual_gate_passed')and gate['binding_SHA256']==bind and gate['checkpoint100_SHA256']==sha(out/'STEP0100/COMPLETE.json')):
            raise PermissionError('ACTUAL_MATCHED_CORE_GATE100_REQUIRED')
        if read(out/'SEGMENT100_TERMINAL_ACTUAL.json')['formal_updates']!=100:raise ValueError('EXACT_SEGMENT100_REQUIRED')
        if len([x for x in seen if x[2]=='FORMAL'])!=100:raise PermissionError('RECONCILE_UNKNOWN_OR_EXTRA_FORMAL_START')
        (p,o),step=restore(out/'STEP0100',bind,'R1','FORMAL');assert step==100
        write(out/'CONTINUATION_ACCEPTED_ACTUAL.json',dict(job=job,gate_SHA256=sha(Path(b['gate100_path'])),
            restored_full_state_step=100,exact_next_step=101,LR_not_restarted=True))
        for step in range(100,250):p,o=apply(p,o,step,'FORMAL')
        save(out/'STEP0250',(p,o),250,bind,'R1','FORMAL')
        write(out/'FORMAL250_TERMINAL_ACTUAL.json',dict(job=job,total_formal_updates=250,second_segment_updates=150,
            training_visits=16000,checkpoints=[0,100,250],no_auto_continuation=True))
    else:raise ValueError(mode)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('binding',type=Path);p.add_argument('out',type=Path)
    p.add_argument('mode',choices=['qual','qualcold','formal100','continue250']);a=p.parse_args()
    preexisting=a.out.exists()
    try:run(a.binding,a.out,a.mode)
    except BaseException as error:
        if a.out.exists()and(a.out/'GPU_STARTED.json').exists()and not(a.out/'FAILURE.json').exists():
            identity=read(a.out/'GPU_STARTED.json')
            if identity['job']==os.environ.get('PBS_JOBID')and not(a.mode=='qual'and preexisting):
                write(a.out/'FAILURE.json',dict(type=type(error).__name__,error=str(error),unknown_START_not_replayed=True,mode=a.mode))
        raise
