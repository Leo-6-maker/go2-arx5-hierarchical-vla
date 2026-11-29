"""One finite H200 qualification or registered SLA-base-only training segment.

No physics, no public-domain graph, no R4/failed checkpoint inheritance. The
qualification performs2 updates, saves full state, computes a next-update
witness, then execs a fresh process and repeats that update from the save.
All4 actual optimizer invocations remain engineering usage.
"""
import argparse,dataclasses,gc,hashlib,json,os,pickle,subprocess,sys,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
LOSS_CACHE={}

def append(path,value):
    with path.open('a')as f:f.write(json.dumps(value)+'\n');f.flush();os.fsync(f.fileno())

def digest_tree(tree):
    import jax
    h=hashlib.sha256()
    for path,value in jax.tree_util.tree_flatten_with_path(tree)[0]:
        a=np.ascontiguousarray(value);h.update(str(path).encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def optimizer():
    import jax,jax.numpy as jnp,optax
    def schedule(peak):
        def rate(count):
            t=count+1;return peak*jnp.where(t<=100,t/100,.1+.45*(1+jnp.cos(jnp.pi*(t-100)/1900)))
        return rate
    txs={k:optax.adamw(schedule(p),b1=.9,b2=.95,eps=1e-8,weight_decay=1e-10)for k,p in [('expert',1e-5),('io',1e-5),('vlm_lora',2e-6)]}
    return optax.multi_transform(txs,lambda active:{k:jax.tree.map(lambda _:k,v)for k,v in active.items()})

def load_data(root):
    folder=root/'F0/PACKAGE';receipt=json.loads((root/'F0/ACTUAL.json').read_bytes())
    for row in receipt['manifest_files']:assert sha(folder/row['file'])==row['sha256']
    arrays={p.stem:np.load(p,mmap_mode='r',allow_pickle=False)for p in folder.glob('*.npy')}
    images=json.loads((folder/'IMAGES.json').read_bytes())['slots'];rows=[json.loads(s)for s in(folder/'ROWS.jsonl').read_text().splitlines()]
    return arrays,images,rows

def batch(data,slots,step):
    import jax,jax.numpy as jnp
    from openpi.models.model import Observation,preprocess_observation
    arrays,images,_=data;ix=arrays['BANK2000'][step,slots];keys=arrays['RNG_KEYS2000'][step,slots]
    key=jnp.asarray(keys);drop=jax.vmap(lambda k:jax.random.bernoulli(k,.25))(key[:,1])
    choose=np.asarray(drop).astype(np.int32);tokens=arrays['tokens'][choose,ix];masks=arrays['token_masks'][choose,ix]
    pixels={};imask={};padding={}
    for name,info in images.items():
        pixels[name]=np.asarray(arrays[name][ix])if info['active']else np.full((len(ix),*info['shape']),info['constant'],dtype=info['dtype'])
        imask[name]=np.full(len(ix),info['active'],bool)
        padding[name]=np.asarray(arrays[name+'_padding'][ix])if info['active']else np.zeros((len(ix),224,224),bool)
    obs=jax.device_put(Observation.from_dict(dict(image=pixels,image_mask=imask,image_padding_mask=padding,state=np.asarray(arrays['state'][ix]),tokenized_prompt=tokens,tokenized_prompt_mask=masks)))
    def augment(k,o):
        b=jax.tree.map(lambda x:x[None],o);v=preprocess_observation(k,b,train=True,sf_align=True)
        return jax.tree.map(lambda x:x[0],v)
    transformed=jax.vmap(augment)(key[:,0],obs)
    obs=dataclasses.replace(transformed,image_padding_mask=obs.image_padding_mask)
    noise=jax.vmap(lambda k:jax.random.normal(k,(40,32),dtype=jnp.float32))(key[:,2])
    tau=jax.vmap(lambda k:jax.random.beta(k,1.5,1.)*.999+.001)(key[:,3])
    return obs,jax.device_put(np.asarray(arrays['actions'][ix])),jax.device_put(np.asarray(arrays['support'][ix])),noise,tau,ix,choose

def step_once(capsule,graph,parameters,frozen,opt_state,ema,tx,data,step,label):
    import jax,jax.numpy as jnp,optax
    from v91_sla_single_task import loss_and_grad,aggregate
    from v9_math import clip_global
    if id(graph)not in LOSS_CACHE:LOSS_CACHE[id(graph)]=loss_and_grad(graph)
    lossfn=LOSS_CACHE[id(graph)];components=[];losses=[];visits=[];group_norm={};started=time.monotonic()
    for begin in range(0,64,8):
        obs,a,m,n,t,ix,drop=batch(data,np.arange(begin,begin+8),step)
        (value,aux),gradient=lossfn(parameters,frozen,obs,a,m,n,t)
        value.block_until_ready();assert np.isfinite(float(value))
        components.append((8,gradient));losses.append(float(value));visits.extend(ix.tolist())
        append(capsule/'ACTUAL_VISITS.jsonl',dict(phase=label,logical_step=step,micro_start=begin,local_rows=ix.tolist(),drop_state=drop.tolist(),
            actual_noise_sha256=hashlib.sha256(np.asarray(n).tobytes()).hexdigest(),actual_tau_sha256=hashlib.sha256(np.asarray(t).tobytes()).hexdigest()))
    gradient=aggregate(components);gradient,norm,multiplier=clip_global(gradient,1.)
    assert np.isfinite(float(norm))and float(norm)>0
    for name,g in gradient.items():
        value=float(jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32)**2)for x in jax.tree.leaves(g))))
        assert np.isfinite(value)and value>0;group_norm[name]=value
    append(capsule/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',phase=label,logical_step=step,optimizer='ADAMW_SINGLE_GLOBAL_BATCH64',monotonic=time.monotonic()))
    updates,opt_state=tx.update(gradient,opt_state,parameters);parameters=optax.apply_updates(parameters,updates)
    ema=jax.tree.map(lambda old,new:.999*old+.001*new,ema,parameters)
    jax.block_until_ready(parameters)
    for value in jax.tree.leaves(parameters):assert bool(jnp.all(jnp.isfinite(value)))
    result=dict(kind='COMPLETE',phase=label,logical_step=step,loss=float(np.mean(losses)),gradient_norm=float(norm),clip_multiplier=float(multiplier),
        group_gradient_norms=group_norm,real_samples=64,unique_windows=len(set(visits)),
        phase_visits=dict(__import__('collections').Counter(data[2][i]['phase']for i in visits)),
        episode_visits=dict(__import__('collections').Counter(data[2][i]['episode']for i in visits)),wall_seconds=time.monotonic()-started)
    append(capsule/'OPTIMIZER_INVOCATIONS.jsonl',result);print('REAL_H200_UPDATE',json.dumps(result),flush=True)
    return parameters,opt_state,ema,result

def save(path,graph,parameters,frozen,opt_state,ema,step,binding,frozen_reference=None):
    import jax
    path.mkdir(mode=0o700);members=[]
    tree=dict(parameters=parameters,frozen=frozen,optimizer=opt_state,ema=ema)
    pairs,definition=jax.tree_util.tree_flatten_with_path(tree);leaves=[v for _,v in pairs]
    # NNX graph contains local initializer closures. Recreate it from pinned
    # config/source on restore; pickle only array-tree metadata, never closures.
    with(path/'structure.pkl').open('xb')as f:pickle.dump(definition,f,protocol=5)
    frozen_rows={}
    if frozen_reference is not None:
        base=json.loads((frozen_reference/'COMPLETE.json').read_bytes());assert base['binding_sha256']==binding
        frozen_rows={r['tree_path']:r for r in base['members']if r['root_role']=='frozen'}
    for i,value in enumerate(leaves):
        p=path/f'{i:06d}.npy';role=pairs[i][0][0].key;key=jax.tree_util.keystr(pairs[i][0])
        if role=='frozen'and frozen_reference is not None:
            row=frozen_rows[key];source=frozen_reference/row['file']
            assert list(value.shape)==row['shape']and str(value.dtype)==row['dtype']and source.stat().st_size==row['bytes']
            # Same immutable capsule's already sealed frozen array; actual
            # values are fingerprinted unchanged before this save. A hardlink
            # keeps every checkpoint complete/readable without rewriting11GB.
            os.link(source,p);assert p.stat().st_ino==source.stat().st_ino
            members.append(dict(row,file=p.name,shared_frozen_source=str(source),storage='SAME_FILESYSTEM_HARDLINK_IDENTICAL_BYTES'))
        else:
            a=np.asarray(value)
            with p.open('xb')as f:np.save(f,a,allow_pickle=False)
            members.append(dict(file=p.name,sha256=sha(p),bytes=p.stat().st_size,shape=list(a.shape),dtype=str(a.dtype),
                tree_path=key,root_role=role))
    # A deployment reader needs no optimizer, EMA or training dataset. Preserve
    # a separately hashed inference-only tree map while full restore stays above.
    _,inference_definition=jax.tree.flatten((parameters,frozen))
    with(path/'inference_tree.pkl').open('xb')as f:pickle.dump(inference_definition,f,protocol=5)
    inference_members=[m for role in('parameters','frozen')for m in members if m['root_role']==role]
    write(path/'INFERENCE.json',dict(step=step,binding_sha256=binding,tree_sha256=sha(path/'inference_tree.pkl'),
        members=inference_members,raw_parameters=True,optimizer_required=False,training_dataset_required=False,
        EMA_loaded=False,graph_config='PINNED_V92_SLA_BASE_H40'))
    write(path/'COMPLETE.json',dict(schema='V92_FULL_MODEL_ADAM_EMA_STATE',step=step,binding_sha256=binding,structure_sha256=sha(path/'structure.pkl'),
        members=members,inference_manifest_sha256=sha(path/'INFERENCE.json'),next_bank_step=step,randomness='FIXED_SEALED_RNG_KEYS2000; cursor=step',frozen_included=True,optimizer_complete=True,EMA_complete=True))
    return sha(path/'COMPLETE.json')

def restore(path,binding):
    import jax
    receipt=json.loads((path/'COMPLETE.json').read_bytes());assert receipt['binding_sha256']==binding
    assert sha(path/'structure.pkl')==receipt['structure_sha256']
    with(path/'structure.pkl').open('rb')as f:definition=pickle.load(f)
    from flax import nnx
    from openpi.models import pi0
    from v91_sla_single_task import config
    box={}
    def graph_shape(key):
        model=pi0.Pi0(config(),rngs=nnx.Rngs(key));graph,state=nnx.split(model);box['graph']=graph;return state
    jax.eval_shape(graph_shape,jax.random.PRNGKey(529910));graph=box['graph']
    leaves=[]
    for row in receipt['members']:
        p=path/row['file'];assert sha(p)==row['sha256'];value=np.load(p,allow_pickle=False)
        if str(value.dtype)!=row['dtype']:
            desired=np.dtype(row['dtype'])
            assert value.dtype.kind=='V'and desired.itemsize==value.dtype.itemsize
            value=value.view(desired) # npy stores ml_dtypes bfloat16 as rawV2.
        assert list(value.shape)==row['shape']and str(value.dtype)==row['dtype'];leaves.append(jax.device_put(value))
    state=jax.tree.unflatten(definition,leaves)
    return graph,state,receipt

def run(root,capsule,mode):
    import jax
    from flax import nnx
    from v91_sla_single_task import init_official
    assert jax.default_backend()=='gpu'and len(jax.devices())==1
    binding_path=capsule/'BINDING.json';binding=json.loads(binding_path.read_bytes());bsha=sha(binding_path)
    assert binding['plan']=='3af4c69f74f1e907bc520fc32655918d72cfdd48'and binding['parent_repo']=='haofuly/SLA_base'
    assert os.environ.get('PBS_JOBID')and os.getuid()==22182 and time.time()<1796445712
    from hopper_pbs import native
    row=native(os.environ['PBS_JOBID']);assert row['job_state']=='R'and row['project']=='CFP04-CF-007'and row['Job_Owner'].split('@')[0]=='e1192548'
    data=load_data(root);tx=optimizer()
    if mode=='qualify':
        write(capsule/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],pid=os.getpid(),devices=[str(x)for x in jax.devices()],binding_sha256=bsha,optimizer_updates=0))
        proof=json.loads((root/'ASSET_SITE_READY.json').read_bytes());identity=dict(repo='haofuly/SLA_base',revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',verified_destination_root=proof['model_root'])
        graph,params,frozen,ancestry=init_official(Path(proof['model_root'])/'params',identity)
        write(capsule/'INITIALIZATION.json',ancestry);frozen_hash=digest_tree(frozen)
        opt=tx.init(params);ema=jax.tree.map(lambda x:x,params)
        for s in range(2):params,opt,ema,_=step_once(capsule,graph,params,frozen,opt,ema,tx,data,s,'ENGINEERING')
        assert digest_tree(frozen)==frozen_hash
        seal=save(capsule/'STEP2',graph,params,frozen,opt,ema,2,bsha)
        params,opt,ema,result=step_once(capsule,graph,params,frozen,opt,ema,tx,data,2,'ENGINEERING_REFERENCE_NEXT')
        write(capsule/'NEXT_UPDATE_WITNESS.json',dict(checkpoint_sha256=seal,parameters_sha256=digest_tree(params),optimizer_sha256=digest_tree(opt),EMA_sha256=digest_tree(ema),loss=result['loss'],frozen_sha256=frozen_hash))
        print('FULL_SAVE_AND_NEXT_WITNESS_COMPLETE_EXEC_COLD_RESTORE',flush=True)
        os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__)),'restore',str(root),str(capsule)])
    elif mode=='restore':
        graph,state,receipt=restore(capsule/'STEP2',bsha);params=state['parameters'];frozen=state['frozen'];opt=state['optimizer'];ema=state['ema']
        expected=json.loads((capsule/'NEXT_UPDATE_WITNESS.json').read_bytes());assert digest_tree(frozen)==expected['frozen_sha256']
        params,opt,ema,result=step_once(capsule,graph,params,frozen,opt,ema,tx,data,2,'ENGINEERING_COLD_RESTORE_NEXT')
        comparisons=dict(parameters=digest_tree(params)==expected['parameters_sha256'],optimizer=digest_tree(opt)==expected['optimizer_sha256'],EMA=digest_tree(ema)==expected['EMA_sha256'],loss=result['loss']==expected['loss'])
        assert all(comparisons.values()),comparisons
        policy=nnx.merge(graph,params['expert'],params['io'],params['vlm_lora'],frozen)
        obs,_,_,noise,_,_,_=batch(data,np.arange(1),0)
        output=policy.sample_actions(jax.random.PRNGKey(529910),obs,num_steps=10,noise=noise)
        sample=np.asarray(output);assert sample.shape==(1,40,32)and np.isfinite(sample).all()
        np.save(capsule/'DEPLOYMENT_NORMALIZED_H40.npy',sample,allow_pickle=False)
        write(capsule/'QUALIFICATION.json',dict(status='REAL_H200_FULL_SLA_BASE_TARGET_FM_GRADIENT_4OPT_COLD_RESTORE_NEXT_AND_H40_PASS',
            job=os.environ['PBS_JOBID'],binding_sha256=bsha,actual_engineering_optimizer_invocations=4,formal_updates=0,
            full_saved_state_sha256=sha(capsule/'STEP2/COMPLETE.json'),cold_process_pid=os.getpid(),next_step_comparison=comparisons,
            frozen_parameters_bytes_unchanged=True,real_target_batches=True,active_gradients_all3groups=True,
            deployment_H40_shape=list(sample.shape),deployment_generations=1,FM_microbatch_forwards=32,
            engineering_state_not_formal_parent=True,WBC_changes=0,physics_ticks=0))
        print('V92_QUALIFICATION_PASS',flush=True)
    elif mode=='formal':
        assert binding['phase']=='FORMAL'and binding['start_step']==0 and binding['end_step']==250
        qualified=Path(binding['qualification_receipt']['path']);assert sha(qualified)==binding['qualification_receipt']['sha256']
        q=json.loads(qualified.read_bytes());assert q['status']=='REAL_H200_FULL_SLA_BASE_TARGET_FM_GRADIENT_4OPT_COLD_RESTORE_NEXT_AND_H40_PASS'
        write(capsule/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],pid=os.getpid(),devices=[str(x)for x in jax.devices()],binding_sha256=bsha,formal_updates=0))
        proof=json.loads((root/'ASSET_SITE_READY.json').read_bytes())
        identity=dict(repo='haofuly/SLA_base',revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',verified_destination_root=proof['model_root'])
        graph,params,frozen,ancestry=init_official(Path(proof['model_root'])/'params',identity)
        write(capsule/'INITIALIZATION.json',ancestry);frozen_hash=digest_tree(frozen);opt=tx.init(params);ema=jax.tree.map(lambda x:x,params)
        save(capsule/'STEP0000',graph,params,frozen,opt,ema,0,bsha)
        started=time.monotonic()
        for step in range(250):
            # No command can extend the fixed segment. A future continuation
            # is separately admitted after this endpoint and Core screening.
            params,opt,ema,result=step_once(capsule,graph,params,frozen,opt,ema,tx,data,step,'FORMAL')
            if step+1 in(100,250):
                assert digest_tree(frozen)==frozen_hash
                seal=save(capsule/f'STEP{step+1:04d}',graph,params,frozen,opt,ema,step+1,bsha,frozen_reference=capsule/'STEP0000')
                write(capsule/f'STEP{step+1:04d}_SEALED.json',dict(step=step+1,checkpoint_sha256=seal,job=os.environ['PBS_JOBID'],
                    actual_formal_updates=step+1,actual_FM_visits=64*(step+1),all_exposure_is_repeated1419_windows=True,
                    actual_episode_count=20,frozen_parameters_unchanged=True,raw_and_EMA_complete=True,
                    wall_seconds=time.monotonic()-started))
                print('FORMAL_ENDPOINT_SEALED',step+1,seal,flush=True)
        write(capsule/'TERMINAL.json',dict(status='FORMAL_SEGMENT250_COMPLETE_NOT_SCIENTIFIC_GATE',job=os.environ['PBS_JOBID'],formal_updates=250,
            visits=16000,checkpoint_sha256=sha(capsule/'STEP0250/COMPLETE.json'),qualification_endpoint_not_used_as_parent=True,
            real_parent='OFFICIAL_SLA_BASE_FRESH_ADAM',automatic_continuation=False,physics_ticks=0))
    else:raise ValueError('Unknown bound phase')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('qualify','restore','formal'));p.add_argument('root',type=Path);p.add_argument('capsule',type=Path);a=p.parse_args()
    try:run(a.root,a.capsule,a.mode)
    except Exception as e:
        if a.capsule.exists()and not(a.capsule/'FAILURE.json').exists():write(a.capsule/'FAILURE.json',dict(error_type=type(e).__name__,error=str(e),pid=os.getpid(),job=os.environ.get('PBS_JOBID'),do_not_retry_unknown=True,physics_ticks=0))
        raise
