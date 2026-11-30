"""Prepared J/M qualification4 + fresh250 each in one existing PBS allocation.

No scheduler submission and no network/optimizer work on import. Real three-D9
admission and sealed matching data are checked BEFORE importing JAX.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np
from v97_f9_dataset_contract import FIELDS,load_binding,sha


def write(path,value):
    with Path(path).open('x')as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def append(path,value):
    with Path(path).open('a')as f:f.write(json.dumps(value)+'\n');f.flush();os.fsync(f.fileno())


def started_updates(path):
    return {(r['role'],r['step'],r['kind'])for r in map(json.loads,path.read_text().splitlines())if r['event']=='START'}if path.exists()else set()


def start_once(path,seen,role,step,kind):
    key=(role,step,kind)
    if key in seen:raise PermissionError('KNOWN_OR_UNKNOWN_UPDATE_START_NEVER_REPLAYED')
    append(path,dict(event='START',role=role,step=step,kind=kind));seen.add(key)


def failure_receipt_if_owned(binding,out,mode,error,preexisting):
    """A refused duplicate qJ must never write into an existing job's directory."""
    if mode=='qJ'and preexisting:return False
    started=out/'GPU_STARTED.json'
    if not started.exists():return False
    value=json.loads(started.read_bytes())
    if value.get('job')!=os.environ.get('PBS_JOBID')or value.get('binding_SHA256')!=sha(binding):return False
    if(out/'FAILURE.json').exists():return False
    write(out/'FAILURE.json',dict(type=type(error).__name__,error=str(error),mode=mode,
        unknown_START_not_replayed=True,no_auto_retry=True))
    return True


def fingerprint(tree):
    import jax
    h=hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        a=np.asarray(leaf);h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def save(path,state,step,binding,role,kind):
    import jax
    path.mkdir(mode=0o700)
    leaves,tree=jax.tree.flatten(state)
    with(path/'state.npz').open('xb')as f:np.savez(f,**{f'a{i}':np.asarray(x)for i,x in enumerate(leaves)})
    with(path/'tree.pkl').open('xb')as f:pickle.dump(tree,f)
    write(path/'COMPLETE.json',dict(step=step,binding_SHA256=binding,role=role,kind=kind,
        files={name:sha(path/name)for name in ['state.npz','tree.pkl']},state_fingerprint=fingerprint(state),
        only_new_head_and_Adam=True,Control_or_SLA_arrays_in_checkpoint=False))


def restore(path,binding,role,kind):
    import jax
    c=json.loads((path/'COMPLETE.json').read_bytes())
    if c['binding_SHA256']!=binding or c['role']!=role or c['kind']!=kind:raise ValueError('F9_ROLE_OR_STATE_KIND_MISMATCH')
    for n,d in c['files'].items():
        if sha(path/n)!=d:raise ValueError('F9_COMPLETE_MEMBER_HASH_CHANGED')
    with(path/'tree.pkl').open('rb')as f:tree=pickle.load(f)
    with np.load(path/'state.npz',allow_pickle=False)as f:
        state=jax.tree.unflatten(tree,[jax.device_put(f[f'a{i}'])for i in range(len(f.files))])
    if fingerprint(state)!=c['state_fingerprint']:raise ValueError('F9_FULL_STATE_RESTORE_MISMATCH')
    return state,c['step']


def run(binding_path,out,mode):
    binding,arrays,rows,visits=load_binding(binding_path) # Must fail before GPU if D9 absent.
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    import optax
    import v97_pose_math as head
    if jax.default_backend()!='gpu'or len(jax.local_devices())!=1 or'H200'not in jax.local_devices()[0].device_kind:
        raise PermissionError('ACTUAL_SINGLE_H200_QUALIFICATION_ALLOCATION_REQUIRED')
    job=os.environ.get('PBS_JOBID')
    if not job:raise PermissionError('EXISTING_REAL_PBS_JOB_REQUIRED_NO_LOCAL_OR_SPOOFED_DISPATCH')
    import v97_f9_dataset_contract as contract
    if(binding['math_source_SHA256']!=sha(Path(head.__file__))or binding['worker_SHA256']!=sha(Path(__file__))
        or binding['dataset_contract_SHA256']!=sha(Path(contract.__file__))):
        raise ValueError('F9_MATH_OR_WORKER_CODE_CHANGED')
    out=Path(out);bind=sha(binding_path)
    if time.time()>=binding['execution_deadline_epoch']-60:raise TimeoutError('NO_ACTUAL_TRAINING_TIME_WITH_SAVE_EXIT_RESERVE')
    if binding['execution_deadline_epoch']>1796445712:raise ValueError('ORIGINAL_DEADLINE_CANNOT_EXPAND')
    if mode=='qJ':
        if out.exists():raise FileExistsError('RESOLVE_EXISTING_PBS_IDENTITY_NEVER_REPEAT_UNKNOWN')
        out.mkdir(mode=0o700);(out/'J').mkdir();(out/'M').mkdir()
        write(out/'GPU_STARTED.json',dict(job=job,device=jax.local_devices()[0].device_kind,binding_SHA256=bind,
            formal_each=250,qualification_updates_total=4,only_new_head=True,no_SLA_or_Control_state_imported=True))
    else:
        started=json.loads((out/'GPU_STARTED.json').read_bytes())
        if started['job']!=job or started['binding_SHA256']!=bind:raise ValueError('SAME_ACTUAL_PBS_OWNER_AND_BINDING_REQUIRED')
        if(out/'FAILURE.json').exists():raise PermissionError('FAILED_OR_UNKNOWN_RUN_NEVER_AUTO_RESUMED')
    role='J'if mode in ['qJ','qJcold','formalJ']else'M';folder=out/role
    invocations=out/'OPTIMIZER_INVOCATIONS.jsonl'
    started_keys=started_updates(invocations)
    def rate(count):
        t=j.asarray(count+1,j.float32)
        return j.where(t<=20,j.float32(.001)*t/j.float32(20),
            j.float32(.0001)+j.float32(.00045)*(1+j.cos(j.float32(np.pi)*(t-20)/j.float32(230))))
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(rate,b1=.9,b2=.999,eps=1e-8,weight_decay=0.))
    def fresh():
        p=head.initialize_head(jax.random.PRNGKey(539700))
        if sum(x.size for x in jax.tree.leaves(p))!=736024:raise ValueError('F9_PARAMETER_COUNT')
        if any(str(x.dtype)!='float32'for x in jax.tree.leaves(p)):raise ValueError('FRESH_HEAD_FLOAT32_REQUIRED')
        if np.count_nonzero(np.asarray(p['w3']))or np.count_nonzero(np.asarray(p['b3'])):raise ValueError('ZERO_FINAL_OUTPUT_REQUIRED')
        return p,tx.init(p)
    def loss(p,data):
        x,*physical=data
        return head.latent_loss(head.head_logits(p,x),*physical,motion=role=='M')
    def update(p,o,data):
        value,g=jax.value_and_grad(loss)(p,data);norm=optax.global_norm(g)
        changes,o=tx.update(g,o,p);p=optax.apply_updates(p,changes)
        finite=j.all(j.stack([j.all(j.isfinite(x))for x in jax.tree.leaves((p,o,g,value))]))
        return p,o,value,norm,finite
    update=jax.jit(update,donate_argnums=(0,1))
    def apply(p,o,step,kind):
        if time.time()>=binding['execution_deadline_epoch']-60:raise TimeoutError('SAVE_EXIT_RESERVE_NO_PARTIAL_NEXT_UPDATE')
        unique=(role,step,kind)
        if unique in started_keys:raise PermissionError('KNOWN_OR_UNKNOWN_UPDATE_START_NEVER_REPLAYED')
        indices=visits[step];data=tuple(jax.device_put(arrays[name][indices])for name in FIELDS)
        key=dict(role=role,step=step,kind=kind)
        append(out/'VISITS.jsonl',dict(**key,indices=indices.tolist(),batch=64,old=48,new_genuine=16))
        start_once(invocations,started_keys,role,step,kind)
        begin=time.monotonic();p,o,value,norm,finite=update(p,o,data)
        jax.block_until_ready((p,o,value,norm,finite))
        row=dict(event='COMPLETE',**key,loss=float(value),gradient_norm=float(norm),finite=bool(finite),seconds=time.monotonic()-begin)
        append(out/'OPTIMIZER_INVOCATIONS.jsonl',row)
        if not row['finite']:raise FloatingPointError('NONFINITE_REAL_HEAD_UPDATE_RETAINED')
        if any(str(x.dtype)!='float32'for x in jax.tree.leaves(p)):raise ValueError('HEAD_PARAMETER_DTYPE_CHANGED')
        print('F9_REAL_UPDATE',json.dumps(row),flush=True)
        return p,o
    def one_zero_probe(p):
        # One sample/component, independent of optimization exposure accounting.
        append(out/'FIXED_COMPONENTS.jsonl',dict(event='START',role=role,component='HEAD_ZERO_PROBE',samples=1))
        logits=np.asarray(head.head_logits(p,jax.device_put(arrays['x'][visits[0,:1]])))
        if np.count_nonzero(logits):raise ValueError('REAL_INITIAL_HEAD_PREDICTION_NOT_ZERO')
        append(out/'FIXED_COMPONENTS.jsonl',dict(event='COMPLETE',role=role,component='HEAD_ZERO_PROBE',samples=1))
    def next_mode(value):
        os.execv(sys.executable,[sys.executable,'-Bu',__file__,str(binding_path),str(out),value])
    if mode in ['qJ','qM']:
        if mode=='qM':
            q=json.loads((out/'J/QUALIFICATION.json').read_bytes());assert q['actual_updates']==2 and q['cold_restored_full_state']
        p,o=fresh();initial=fingerprint(p)
        if role=='M'and initial!=json.loads((out/'J/INITIAL.json').read_bytes())['parameter_fingerprint']:
            raise ValueError('MATCHED_J_M_FRESH_INITIALIZATION_CHANGED')
        write(folder/'INITIAL.json',dict(parameter_fingerprint=initial,optimizer_fingerprint=fingerprint(o),role=role,fresh=True))
        one_zero_probe(p);p,o=apply(p,o,0,'ENGINEERING')
        save(folder/'QUAL_STEP0001',(p,o),1,bind,role,'ENGINEERING')
        next_mode('qJcold'if role=='J'else'qMcold')
    elif mode in ['qJcold','qMcold']:
        (p,o),step=restore(folder/'QUAL_STEP0001',bind,role,'ENGINEERING');assert step==1
        restored=fingerprint((p,o));p,o=apply(p,o,1,'ENGINEERING_COLD_NEXT')
        save(folder/'QUAL_STEP0002',(p,o),2,bind,role,'ENGINEERING')
        final_layer=np.asarray(p['w3']).reshape(256,40,7);final_bias=np.asarray(p['b3']).reshape(40,7)
        motion_nonzero=int(np.count_nonzero(final_layer[...,:6])+np.count_nonzero(final_bias[...,:6]))
        jaw_nonzero=int(np.count_nonzero(final_layer[...,6])+np.count_nonzero(final_bias[...,6]))
        if role=='J'and motion_nonzero:raise ValueError('J_DISABLED_MOTION_PARAMETERS_CHANGED')
        write(folder/'QUALIFICATION.json',dict(actual_updates=2,cold_restored_full_state=True,restored_state_fingerprint=restored,
            resumed_update_finite=True,no_reference_update_repeated=True,formal_updates=0,role=role,
            diagnostic_nonzero_motion_output_parameters=motion_nonzero,diagnostic_nonzero_jaw_output_parameters=jaw_nonzero,
            M_per_axis_nonzero_not_a_post_hoc_scientific_gate=True))
        next_mode('qM'if role=='J'else'formalJ')
    elif mode in ['formalJ','formalM']:
        for arm in ['J','M']:
            q=json.loads((out/arm/'QUALIFICATION.json').read_bytes());assert q['actual_updates']==2 and q['cold_restored_full_state']and q['resumed_update_finite']
        if role=='M':assert json.loads((out/'J/TERMINAL.json').read_bytes())['formal_updates']==250
        p,o=fresh();initial=json.loads((folder/'INITIAL.json').read_bytes())
        if fingerprint(p)!=initial['parameter_fingerprint']or fingerprint(o)!=initial['optimizer_fingerprint']:
            raise ValueError('FORMAL_MUST_USE_FRESH_QUALIFICATION_FREE_STATE')
        save(folder/'STEP0000',(p,o),0,bind,role,'FORMAL');begin=time.monotonic()
        for step in range(250):
            p,o=apply(p,o,step,'FORMAL')
            if step+1 in [100,250]:save(folder/f'STEP{step+1:04d}',(p,o),step+1,bind,role,'FORMAL')
        write(folder/'TERMINAL.json',dict(role=role,formal_updates=250,head_training_visits=16000,old_visits=12000,new_genuine_visits=4000,
            checkpoints=[0,100,250],job=job,seconds=time.monotonic()-begin,fresh_Adam=True,no_automatic_continuation=True))
        if role=='J':next_mode('formalM')
        write(out/'TERMINAL.json',dict(status='F9_J250_M250_COMPLETE_CORE_INDEPENDENT_EVALUATION_PENDING',job=job,
            engineering_updates=4,formal_updates=500,full_checkpoints_each=[0,100,250],fixed_zero_probes=2,
            visits_SHA256=sha(out/'VISITS.jsonl'),Control_or_SLA_weights_or_Adam_loaded=False,
            no_scientific_gate_or_native_success_claim=True,no_automatic_training_continuation=True))
    else:raise ValueError(mode)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('binding',type=Path);p.add_argument('out',type=Path)
    p.add_argument('mode',choices=['qJ','qJcold','qM','qMcold','formalJ','formalM']);a=p.parse_args()
    preexisting=a.out.exists()
    try:run(a.binding,a.out,a.mode)
    except BaseException as error:
        # Absent admission fails before making a run directory or touching a GPU.
        failure_receipt_if_owned(a.binding,a.out,a.mode,error,preexisting)
        raise
