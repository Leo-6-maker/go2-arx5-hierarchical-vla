"""Bounded FE reconstruction, individual IO interventions and FM-step tracing.

Uses the original provider, codec, noise and full H40 sampler. No optimizer,
physics, teacher controller, training qualification or native admission exists.
"""
import argparse,copy,hashlib,importlib.util,json,os,sys,time
from contextlib import closing
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import bind_imports,check_gpu,pin,read,require,sha
from scripts.pi0292.durable import OwnerLock,write
from v8_compact_provider import CPU,R4,PROJECT

ANCHORS=('R4_SAFE_GRASP','R4_SAFE_LIFT','TEACHER-2-LIFT','TEACHER-4-OPEN')
BLOCKS=('action_in_proj','action_out_proj','time_mlp_in','time_mlp_out')
ORIGINAL='5ad324eb7d8c9377ea3139d5bee8eaa8ed04a60fa98878e0630150aec6500d0a'
FE_OUTPUTS={250:'1664cc0578b52c6f6e4d37bab7831351cda3c83d67d912a77c9ac2ec91031680',
 1000:'3749a67a0a5dfc757430b1cb4e253fc27742a0ac913e02f6c7443b0121967482',
 5000:'02b99cd5bff9a100cd3e1a138429f7974f7ab58cfe0294439441338c0fbf32a0'}

def prepare(work,output):
    require(not output.exists(),'Never replace an existing/unknown mechanism run')
    original=read(pin(work/'V7-POSTRESET-EXPERT-37-01/REGISTRY.json',ORIGINAL))
    models=[]
    for step in(250,1000,5000):
        compact=PROJECT/f'v8-fe-step{step:04d}-compact-20261129-01'
        proof=read(compact/'COMPACT_MATERIALIZATION_ACTUAL.json')
        source=PROJECT/f'v71-fe-step{step:04d}-cold-20261129-01/PROVIDER'
        require(proof['source']==str(source)and proof['source_CPU_proof_sha256']==CPU[step]
            and proof['shared_or_LoRA_references']==21 and proof['private_arrays']==8,'Exact registered privateIO+R4 materialization required')
        prior=work/f'V71-FE{step}-FIXED37-01/OUTPUT/ACTUAL.json'
        actual=read(pin(prior,FE_OUTPUTS[step]));require(actual['complete']and len(actual['rows'])==74,'Original complete37x2 FE outputs required')
        rows=[r for r in actual['rows']if r['repeat']==0]
        require(len(rows)==37,'Each fixed state once, not independent reruns')
        for row in rows:pin(prior.parent/row['artifact'],row['artifact_sha256'])
        models.append(dict(step=step,root=str(compact),manifest_sha256=proof['unchanged_manifest_sha256'],
            materialization_sha256=sha(compact/'COMPACT_MATERIALIZATION_ACTUAL.json'),
            baseline=dict(path=str(prior),sha256=FE_OUTPUTS[step],root=str(prior.parent),rows=rows)))
    for frame in original['frames']:pin(frame['input']['path'],frame['input']['sha256'])
    output.mkdir(mode=0o700)
    write(output/'REGISTRY.json',dict(scope='V8_ZERO_OPTIMIZER_FE_MECHANISMS',original_registry_sha256=ORIGINAL,
        original_provider=original['original_provider'],worker=original['worker'],
        frames=original['frames'],original_outputs=original['original_outputs'],models=models,
        anchors=list(ANCHORS),blocks=list(BLOCKS),compact_calls=111,IO_calls=96,trace_calls=16,
        maximum_new_generations=223,maximum_internal_trace_steps=160,post_retirement_calls_not_in_this_run=12,
        optimizer_updates=0,physics_ticks=0,native_admission=False,training_allocation=0))
    print(output/'REGISTRY.json',sha(output/'REGISTRY.json'),flush=True)

def array_identity(value):
    a=np.ascontiguousarray(value)
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())

def measure(registry,expected):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from go2arx5_vla.sla_adapter import batch_v2,scale20k_package
    from go2arx5_vla.sla_adapter.adapt5k_data import AdaptTargetDataset
    from openpi.models import pi0
    from openpi_client.image_tools import resize_with_pad
    from scripts.sla.core_hopper_native_scope import accepted
    from scripts.sla.hopper_site import pinned
    from scripts.sla.mfree_c20_vectorfield_v3 import extracted_fields
    r=read(pin(registry,expected));spec=read(pin(r['worker']['path'],r['worker']['sha256']));bind_imports(spec)
    require(r['scope']=='V8_ZERO_OPTIMIZER_FE_MECHANISMS'and not(registry.parent/'OUTPUT').exists(),'New registered diagnostics only')
    require(sys.executable==spec['python']and os.getuid()==spec['uid']and os.uname().nodename==spec['host']
        and all(os.environ.get(k)==spec['gpu_environment'][k]for k in('CUDA_VISIBLE_DEVICES','JAX_PLATFORMS','XLA_FLAGS','XLA_PYTHON_CLIENT_MEM_FRACTION')),'Original engine and numerical environment')
    path=pin(r['original_provider']['provider_source']['path'],r['original_provider']['provider_source']['sha256'])
    ms=importlib.util.spec_from_file_location('v8_original_provider',path);module=importlib.util.module_from_spec(ms);ms.loader.exec_module(module)
    class CapturedOriginal(module.TargetProvider):
        def __init__(self,graph,*args,**kwargs):
            super().__init__(graph,*args,**kwargs);self.v8_graph=graph
    module.TargetProvider=CapturedOriginal
    out=registry.parent/'OUTPUT';limit=time.monotonic()+7200;rows=[];calls=0
    originals={(x['model'],x['frame'],x['repeat']):x for x in r['original_outputs']['rows']}
    with closing(OwnerLock(Path(spec['neural_owner_lock']))):
        gpu=check_gpu(spec['GPU_uuid'],spec['allocator_limit_bytes'],spec['minimum_host_available_bytes'])
        require(jax.default_backend()=='gpu'and len(jax.local_devices())==1,'Exact CUDA only')
        _,_,receiver=accepted(spec);source=pinned(receiver['input'])['target_D1']
        target=AdaptTargetDataset(source['legacy'],source['captures'],resize_with_pad=resize_with_pad);target.bind_state(source['statistics'])
        out.mkdir(mode=0o700);jax.config.update('jax_compilation_cache_dir',str(out/'jit-cache'))
        write(out/'START.json',dict(registry_sha256=expected,code_sha256=sha(Path(__file__)),gpu=gpu,maximum_new_generations=223,optimizer_updates=0))
        parent=Path(r['original_provider']['root'])
        require(sha(parent/'CHECKPOINT.json')==R4,'Protected R4 common parent')
        base=module.provider_from_manifest(parent,read(parent/'CHECKPOINT.json'),receiver['model'],target,receiver['tokenizer']['path'])
        private,shared=base.active.split(lambda path,_:path[0]in BLOCKS,...)
        template=dict(shared=shared,target=private)
        models={'R4':base};fe_prior={}
        def old(frame,step=None):
            if step is None:
                row=originals['R4',frame['id'],0];root=Path(r['original_outputs']['root']);digest=row['action_sha256']
            else:
                m=next(x for x in r['models']if x['step']==step);row=next(x for x in m['baseline']['rows']if x['frame']==frame['id']);root=Path(m['baseline']['root']);digest=row['artifact_sha256']
            with np.load(pin(root/row['artifact'],digest),allow_pickle=False)as z:return{k:np.asarray(z[k]).copy()for k in('normalized','physical_H40')}
        def predict(model,frame,tag,kind,*,extra=None):
            nonlocal calls
            require(time.monotonic()<limit and calls<223 and not(out/'STOP.json').exists(),'Finite diagnostic lease/call bound')
            calls+=1
            noise=np.asarray(jax.random.normal(jax.random.PRNGKey(frame['noise_id']),(1,40,32)))
            nsha=hashlib.sha256(noise.tobytes()).hexdigest()
            require(nsha==originals['R4',frame['id'],0]['noise_sha256'],'Original actual CUDA noise changed')
            write(out/(tag+'.ENTERED.json'),dict(call=calls,kind=kind,frame=frame['id'],noise_sha256=nsha))
            with np.load(pin(frame['input']['path'],frame['input']['sha256']),allow_pickle=False)as packet:
                result=model.predict(packet['state_eef10'],[packet['body_rgb'],packet['wrist_rgb']],frame['language'],packet['T_policy_from_mount'],noise_id=frame['noise_id'],previous_reference=frame['previous_command'])
                result['p10_up_request_mm']=float(1000*(np.asarray(result['physical_H40'])[:10,2].max()-packet['state_eef10'][2]))
            require(np.asarray(result['normalized']).shape==(1,40,32)and np.asarray(result['physical_H40']).shape==(40,10)
                and all(np.isfinite(result[k]).all()for k in('normalized','physical_H40')),'Finite unchanged full H40 required')
            artifact=out/(tag+'.npz')
            with artifact.open('xb')as f:np.savez(f,normalized=result['normalized'],physical_H40=result['physical_H40'])
            row=dict(call=calls,kind=kind,tag=tag,frame=frame['id'],artifact=artifact.name,artifact_sha256=sha(artifact),
                arrays={k:array_identity(result[k])for k in('normalized','physical_H40')},noise_sha256=nsha,
                g7=result['G7_gripper_speed'],p10_up_request_mm=result['p10_up_request_mm'],**(extra or{}))
            rows.append(row);return result,row
        for entry in r['models']:
            root=Path(entry['root']);pin(root/'COMPACT_MATERIALIZATION_ACTUAL.json',entry['materialization_sha256'])
            manifest=read(pin(root/'CHECKPOINT.json',entry['manifest_sha256']))
            values=scale20k_package.read_weights(root,manifest['arrays'],template)
            model=copy.copy(base);model.active=nnx.State.merge(values['shared'],values['target']);models[entry['step']]=model
            for frame in r['frames']:
                tag=f"COMPACT-FE{entry['step']}-{frame['id']}";result,row=predict(model,frame,tag,'COMPACT_RECONSTRUCTION',extra=dict(step=entry['step']))
                prior=old(frame,entry['step']);row['bit_exact_original_arrays']=all(array_identity(result[k])==array_identity(prior[k])for k in prior)
                write(out/(tag+'.RETURNED.json'),row)
                require(row['bit_exact_original_arrays'],'Compact representation changed the original inference')
            write(out/f"COMPACT_FE{entry['step']}_ACTUAL.json",dict(complete=True,conditions=37,bit_exact_original_arrays=True,model_manifest_sha256=entry['manifest_sha256'],full_training_checkpoint_retirement=False))
        frames=[next(f for f in r['frames']if f['id']==n)for n in ANCHORS]
        for step in(250,1000,5000):
            for block in BLOCKS:
                for direction in('FE_block_into_R4','R4_block_into_FE'):
                    starting,donor=(base,models[step])if direction=='FE_block_into_R4'else(models[step],base)
                    active=jax.tree.map(lambda x:x,starting.active)
                    pure=active.to_pure_dict();pure[block]=donor.active.to_pure_dict()[block];active.replace_by_pure_dict(pure)
                    model=copy.copy(base);model.active=active
                    for frame in frames:
                        tag=f'IO-FE{step}-{block}-{direction}-{frame["id"]}'
                        result,row=predict(model,frame,tag,'SINGLE_BLOCK_BIDIRECTIONAL_COUNTERFACTUAL',extra=dict(step=step,block=block,direction=direction))
                        row['from_original']={}
                        for label,s in(('R4',None),(f'FE{step}',step)):
                            prior=old(frame,s);d=np.asarray(result['physical_H40'])-prior['physical_H40']
                            row['from_original'][label]=dict(p10_xyz_RMS_mm=float(1000*np.sqrt(np.mean(d[:10,:3]**2))),p10_jaw_MAE_mm=float(40*np.abs(d[:10,9]).mean()))
                        write(out/(tag+'.RETURNED.json'),row)
        write(out/'IO_COUNTERFACTUAL_ACTUAL.json',dict(complete=True,calls=96,rows=[x for x in rows if x['kind']=='SINGLE_BLOCK_BIDIRECTIONAL_COUNTERFACTUAL'],trained_policy=False,native_admission=False))
        fields,_=extracted_fields(batch_v2,pi0)
        def sample_trace(active,frozen,observation,noise):
            with jax.default_matmul_precision('highest'):
                policy=nnx.merge(base.v8_graph,active,frozen);prefix=fields['prefix_field'](policy,observation)
                def body(carry,_):
                    x,tau=carry;v=fields['cache_field'](policy,*prefix,x,tau);y=x+(-1./10)*v
                    return(y,tau+(-1./10)),(x,tau,v,y)
                (final,_),history=jax.lax.scan(body,(noise,jnp.asarray(1.,jnp.float32)),xs=None,length=10)
                return final,history
        trace=jax.jit(sample_trace);trace_rows=[]
        for key in('R4',250,1000,5000):
            model=copy.copy(models[key]);holder={}
            def traced(active,frozen,observation,noise):
                final,history=trace(active,frozen,observation,noise);holder['history']=jax.tree.map(np.asarray,history);return final
            model.infer=traced
            for frame in frames:
                tag=f'TRACE-{key}-{frame["id"]}';result,row=predict(model,frame,tag,'TEN_FM_GENERATION_STEPS',extra=dict(model=key))
                prior=old(frame,None if key=='R4'else key)
                row['bit_exact_original_final']=all(array_identity(result[k])==array_identity(prior[k])for k in prior)
                history=out/(tag+'.history.npz')
                with history.open('xb')as f:np.savez(f,x_before=holder['history'][0],tau=holder['history'][1],velocity=holder['history'][2],x_after=holder['history'][3])
                row.update(history=history.name,history_sha256=sha(history),FM_steps=10,H40_points=40,
                    per_step_velocity_norm=[float(np.linalg.norm(x))for x in holder['history'][2]])
                write(out/(tag+'.RETURNED.json'),row);trace_rows.append(row)
        require(calls==223,'Complete finite condition population required')
        write(out/'TRACE_ACTUAL.json',dict(complete=True,rows=trace_rows,attribution_qualified=all(x['bit_exact_original_final']for x in trace_rows),FM_evaluations=160))
        write(out/'ACTUAL.json',dict(scope=r['scope'],registry_sha256=expected,complete=True,actual_new_generations=calls,
            compact_calls=111,IO_calls=96,trace_calls=16,trace_attribution_qualified=all(x['bit_exact_original_final']for x in trace_rows),
            rows=rows,optimizer_invocations=0,physics_ticks=0,native_admission=False,failed_lineage_continuation=False))
        print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','measure'));p.add_argument('first',type=Path);p.add_argument('second');a=p.parse_args()
    if a.mode=='prepare':prepare(a.first,Path(a.second))
    else:measure(a.first,a.second)
