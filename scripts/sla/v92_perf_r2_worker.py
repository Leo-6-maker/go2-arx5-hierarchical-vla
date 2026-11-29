"""Readmitted performance R2: B64 first, B32 fallback, real end-to-end applies.

At most8 engineering applies:3 matched steps per feasible arm (64 and32),
then one selected next-step witness and one cold replay. Formal weights never
change. Pure-array compilation boundary fixes R1 without disabling type checks.
"""
import argparse,dataclasses,gc,hashlib,json,os,statistics,sys,threading,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_fast_worker import append,load_data,restore,save,optimizer,digest_tree
from v92_perf_worker import model_telemetry,tree_compare

def event(out,label,**extra):
    append(out/'STAGES.jsonl',dict(label=label,monotonic_s=time.monotonic(),epoch_s=time.time(),**extra))

def plain(inputs):
    # Keep immutable array references; dataclasses.asdict would deepcopy them.
    return({f.name:getattr(inputs[0],f.name)for f in dataclasses.fields(inputs[0])},*inputs[1:])

def obs_inputs(inputs):
    from openpi.models.model import Observation
    return(Observation(**inputs[0]),*inputs[1:])

def clone(tree):
    import jax,jax.numpy as jnp
    return jax.tree.map(lambda x:jnp.array(x,copy=True),tree)

def separate(active,opt,ema,frozen):
    import jax
    seen=set()
    for tree in(active,opt,ema,frozen):
        for leaf in jax.tree.leaves(tree):
            if leaf.size==0:continue
            ptr=int(leaf.unsafe_buffer_pointer());assert ptr not in seen,'DONATION_BUFFER_ALIAS';seen.add(ptr)

def execute(out,compiled,parameters,frozen,opt,ema,inputs,step,label):
    import jax
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',label=label,logical_step=step,PID=os.getpid()))
    parameters,opt,ema,metrics=compiled(parameters,frozen,opt,ema,inputs);jax.block_until_ready((parameters,opt,ema,metrics))
    assert bool(metrics['all_finite'])and all(float(v)>0 for v in metrics['group_gradient_norms'].values())
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='COMPLETE',label=label,logical_step=step,PID=os.getpid(),loss=float(metrics['loss']),
        gradient_norm=float(metrics['gradient_norm']),group_gradient_norms={k:float(v)for k,v in metrics['group_gradient_norms'].items()}))
    return parameters,opt,ema,metrics

def make_real_inputs(data,steps):
    import jax
    from v92_perf_kernels import make_preprocess,host_payload
    prep=make_preprocess();result=[]
    for step in steps:
        payload,rows=host_payload(data,step);values,drop=prep(jax.device_put(payload));jax.block_until_ready(values)
        result.append(plain(values))
    return prep,result

def run(root,out,mode):
    import jax
    from hopper_pbs import native
    from v92_perf_kernels import make_gradient,make_update,Prefetch,host_payload
    from v91_sla_single_task import loss_and_grad,aggregate
    assert os.getuid()==22182 and jax.default_backend()=='gpu'and len(jax.devices())==1
    binding_path=out/'BINDING.json';binding=json.loads(binding_path.read_bytes());bsha=sha(binding_path)
    assert binding['scope']=='V92_F_PERF_R2_ENGINEERING_MAX8_ACTUAL_WITHIN1H'and binding['engineering_updates_max']==8
    current=native(os.environ['PBS_JOBID']);assert current['job_state']=='R'and current['Job_Owner'].split('@')[0]=='e1192548'
    stop=threading.Event();watch=threading.Thread(target=model_telemetry,args=(out,stop),daemon=True);watch.start()
    tx=optimizer();data=load_data(root)
    try:
        if mode=='cold':
            graph,state,_=restore(out/'STEP0253',bsha);expected=json.loads((out/'NEXT_WITNESS.json').read_bytes())
            prep,values=make_real_inputs(data,[253]);fn=make_update(graph,tx,expected['microbatch'],donate=True)
            separate(state['parameters'],state['optimizer'],state['ema'],state['frozen'])
            p,o,e,result=execute(out,fn,state['parameters'],state['frozen'],state['optimizer'],state['ema'],values[0],253,'COLD_NEXT')
            checks=dict(parameters=digest_tree(p)==expected['parameters_sha256'],optimizer=digest_tree(o)==expected['optimizer_sha256'],
                EMA=digest_tree(e)==expected['EMA_sha256'],frozen=digest_tree(state['frozen'])==expected['frozen_sha256'],loss=float(result['loss'])==expected['loss'])
            assert all(checks.values()),checks
            ledger=[json.loads(x)for x in(out/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
            complete=sum(x['kind']=='COMPLETE'for x in ledger);assert complete==sum(x['kind']=='START'for x in ledger)==expected['applies_before_cold']+1<=8
            write(out/'QUALIFICATION.json',dict(status='R2_REAL_END_TO_END_BRANCHES_AND_DONATION_COLD_NEXT_PASS_NOT_SCIENCE_GATE',
                actual_engineering_updates=complete,formal_updates=0,microbatch=expected['microbatch'],checks=checks,
                full_HOLD_decode_separate_required=True,formal_release_allowed=False,physics_ticks=0))
            return
        producer=root/'F2-FORMAL-0000-0250-01';parent=producer/'STEP0250'
        assert native('740019.hopper-m-02')['job_state']=='F'and sha(parent/'COMPLETE.json')==binding['parent_complete_sha256']
        event(out,'RESTORE_BEGIN');graph,state,_=restore(parent,sha(producer/'BINDING.json'));event(out,'RESTORE_DONE')
        p0,frozen,o0,e0=state['parameters'],state['frozen'],state['optimizer'],state['ema'];frozen_sha=digest_tree(frozen)
        # Cache is private to this exact source/runtime/flags/GPU/shape scope.
        jax.config.update('jax_compilation_cache_dir',str(out/'PRIVATE_JAX_CACHE'))
        write(out/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],PID=os.getpid(),memory_stats=jax.devices()[0].memory_stats(),
            parameter_dtypes=sorted({str(x.dtype)for x in jax.tree.leaves(p0)}),frozen_dtypes=sorted({str(x.dtype)for x in jax.tree.leaves(frozen)}),
            cache_binding=dict(code=binding['code_commit'],jax=jax.__version__,device=str(jax.devices()[0]),preallocate=os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'),fraction=os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'))))
        prep,values=make_real_inputs(data,[250,251,252,253]);lf=loss_and_grad(graph)
        event(out,'ORIGINAL8_GRAD_WARM');warm=lf(p0,frozen,*jax.tree.map(lambda x:x[:8],obs_inputs(values[0])));jax.block_until_ready(warm);del warm
        baseline=[];baseline_time=[]
        for inputs in values[:3]:
            clock=time.monotonic();parts=[];losses=[]
            for begin in range(0,64,8):
                data8=jax.tree.map(lambda x:x[begin:begin+8],obs_inputs(inputs));(loss,_),g=lf(p0,frozen,*data8);jax.block_until_ready((loss,g));parts.append((8,g));losses.append(float(loss))
            g=aggregate(parts);jax.block_until_ready(g);baseline_time.append(time.monotonic()-clock);baseline.append((jax.tree.map(lambda x:np.asarray(x),g),float(np.mean(losses))));del g,parts
        write(out/'ORIGINAL8_GRAD_ONLY.json',dict(steady_seconds=baseline_time,actual_optimizer_updates=0,not_end_to_end=True))
        # A telemetry sample must identify actual unpartitioned physical HBM.
        telemetry=[json.loads(l)for l in(out/'GPU_TELEMETRY.jsonl').read_text().splitlines()];gpu=next(x['GPU']for x in reversed(telemetry)if 'GPU'in x)
        assert 'H200'in gpu['name']and gpu['mig.mode.current']=='Disabled';total=float(gpu['memory.total'])*1024**2
        arms=[];best=None;best_values=None;actual_applies=0
        for micro in(64,32,16,8):
            event(out,'GRAD_COMPILE_BEGIN',microbatch=micro);fn=make_gradient(graph,micro);clock=time.monotonic()
            try:
                compiled=fn.lower(p0,frozen,values[0]).compile();compile_s=time.monotonic()-clock;memory=compiled.memory_analysis()
                live=jax.devices()[0].memory_stats()['bytes_in_use'];bound=live+memory.temp_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
                if bound>.90*total:
                    write(out/f'MICRO{micro}_SKIPPED.json',dict(reason='COMPILED_MEMORY_BOUND_EXCEEDS90PCT',bound_bytes=bound,total_HBM=total,actual_updates=0));continue
                warm=compiled(p0,frozen,values[0]);jax.block_until_ready(warm);del warm;times=[];numerical=[]
                for i,inputs in enumerate(values[:3]):
                    clock=time.monotonic();grad,loss=compiled(p0,frozen,inputs);jax.block_until_ready((grad,loss));times.append(time.monotonic()-clock)
                    n=tree_compare(baseline[i][0],grad);n['loss_relative_difference']=abs(float(loss)-baseline[i][1])/(abs(baseline[i][1])+1e-30);numerical.append(n);del grad
                (out/f'MICRO{micro}_HLO.txt').open('x').write(compiled.as_text())
                write(out/f'MICRO{micro}_GRAD_ONLY.json',dict(compile_seconds=compile_s,seconds=times,numerical=numerical,compiled_memory_bound=bound,
                    memory_stats=jax.devices()[0].memory_stats(),actual_optimizer_updates=0))
            except Exception as exc:
                text=str(exc)
                if not any(s in text.lower()for s in('out of memory','resource_exhausted','failed to allocate')):raise
                write(out/f'MICRO{micro}_GRAD_OOM.json',dict(error=text,actual_optimizer_updates=0,large_shape_failed_readonly=True));jax.clear_caches();gc.collect();continue
            if not all(n['cosine']>.99 and n['relative_L2']<.05 for n in numerical):
                write(out/f'MICRO{micro}_NUMERIC_REVIEW.json',dict(numerical=numerical,retain_original8_if_no_match=True));continue
            # Compile the full donated update before any accounted invocation.
            active,opt,ema=clone(p0),clone(o0),clone(e0);separate(active,opt,ema,frozen)
            update=make_update(graph,tx,micro,donate=True);clock=time.monotonic();update=update.lower(active,frozen,opt,ema,values[0]).compile();update_compile=time.monotonic()-clock
            memory=update.memory_analysis();live=jax.devices()[0].memory_stats()['bytes_in_use']
            bound=live+memory.temp_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
            if bound>.90*total:
                write(out/f'MICRO{micro}_UPDATE_SKIPPED.json',dict(reason='FULL_UPDATE_MEMORY_BOUND',bound=bound,actual_updates=0));del active,opt,ema;gc.collect();continue
            pipeline=Prefetch(data,[250,251,252],depth=2);end_to_end=[]
            try:
                for step in(250,251,252):
                    start=time.monotonic();observed,payload,rows=next(pipeline);assert observed==step
                    inputs,drop=prep(jax.device_put(payload));inputs=plain(inputs)
                    append(out/'ACTUAL_VISITS.jsonl',dict(phase='PERF_R2',microbatch=micro,step=step,rows=rows.tolist(),keys_sha256=hashlib.sha256(payload['keys'].tobytes()).hexdigest()))
                    active,opt,ema,metrics=execute(out,update,active,frozen,opt,ema,inputs,step,f'MICRO{micro}_E2E');actual_applies+=1
                    append(out/'ACTUAL_RNG.jsonl',dict(microbatch=micro,step=step,noise_sha256=hashlib.sha256(np.asarray(inputs[3]).tobytes()).hexdigest(),tau_sha256=hashlib.sha256(np.asarray(inputs[4]).tobytes()).hexdigest(),drop=np.asarray(drop).tolist()))
                    elapsed=time.monotonic()-start;end_to_end.append(elapsed);event(out,'REAL_FULL_STEP_DONE',microbatch=micro,step=step,seconds=elapsed)
            finally:pipeline.close()
            record=dict(microbatch=micro,actual_updates=3,steady_compiled_end_to_end_seconds=end_to_end,p50=float(np.median(end_to_end)),p95=float(np.percentile(end_to_end,95)),
                effective_samples_per_second=float(64/np.median(end_to_end)),update_compile_seconds=update_compile,
                includes='HOST_PREFETCH_WAIT_H2D_PREPROCESS_FULL_FWD_BWD_CLIP_ADAM_EMA_FINITE_D2H_AUDIT_LOG',n3_timing_limit=True)
            write(out/f'MICRO{micro}_END_TO_END.json',record);arms.append(record)
            if best is None or record['p50']<best['p50']:
                best=record;best_values=(active,opt,ema)
            else:del active,opt,ema
            # Only64+32 if both fit. Otherwise one smaller fallback concludes.
            if micro==32 or len(arms)==2 or micro<32:break
        assert best is not None and actual_applies<=6,'No finite reliable configuration'
        write(out/'SELECTION.json',dict(chosen=best,arms=arms,selected_on_actual_end_to_end=True,formal_successor_allowed=False))
        active,opt,ema=best_values;assert digest_tree(frozen)==frozen_sha
        event(out,'SAVE253_BEGIN');save(out/'STEP0253',graph,active,frozen,opt,ema,253,bsha);event(out,'SAVE253_DONE')
        update=make_update(graph,tx,best['microbatch'],donate=True)
        active,opt,ema,result=execute(out,update,active,frozen,opt,ema,values[3],253,'REFERENCE_NEXT');actual_applies+=1
        write(out/'NEXT_WITNESS.json',dict(microbatch=best['microbatch'],parameters_sha256=digest_tree(active),optimizer_sha256=digest_tree(opt),EMA_sha256=digest_tree(ema),
            loss=float(result['loss']),frozen_sha256=frozen_sha,applies_before_cold=actual_applies))
        stop.set();watch.join(timeout=3);os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__)),'cold',str(root),str(out)])
    finally:stop.set();watch.join(timeout=3)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','cold'));p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    try:run(a.root,a.output,a.mode)
    except BaseException as exc:
        if a.output.exists()and not(a.output/'FAILURE.json').exists():write(a.output/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),actual_update_ledger_preserved=True,unknown_start_not_assumed_zero=True))
        raise
