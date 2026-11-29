"""Prepared finite H200 performance qualification; never submits or continues.

Must be admitted after formal250 F/0 using the existing Journal. Six actual
engineering optimizer invocations maximum (including the cold next repeat),
one-hour reservation, no mutation of formal checkpoints. All grad-only timings
are labelled separately. This worker is not yet GPU-qualified.
"""
import argparse,dataclasses,hashlib,json,os,statistics,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_fast_worker import append,digest_tree,load_data,optimizer,restore,save,step_once

def tree_compare(a,b):
    import jax,jax.numpy as jnp
    left=jax.tree.leaves(a);right=jax.tree.leaves(b)
    dot=sum(jnp.sum(x.astype(jnp.float32)*y.astype(jnp.float32))for x,y in zip(left,right,strict=True))
    aa=sum(jnp.sum(x.astype(jnp.float32)**2)for x in left);bb=sum(jnp.sum(y.astype(jnp.float32)**2)for y in right)
    delta=sum(jnp.sum((x.astype(jnp.float32)-y.astype(jnp.float32))**2)for x,y in zip(left,right,strict=True))
    return dict(relative_L2=float(jnp.sqrt(delta/(aa+1e-30))),cosine=float(dot/jnp.sqrt(aa*bb+1e-30)))

def model_telemetry(out,stop):
    """Inside the allocation, sample only this process's physical device."""
    import csv
    uuid=None
    while not stop.is_set():
        try:
            if uuid is None:
                rows=csv.reader(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True).splitlines())
                found=[r[1].strip()for r in rows if int(r[0].strip())==os.getpid()]
                if found:uuid=found[0]
            if uuid:
                fields='uuid,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,clocks.sm,mig.mode.current'
                values=next(csv.reader(subprocess.check_output(['nvidia-smi',f'--id={uuid}',f'--query-gpu={fields}','--format=csv,noheader,nounits'],text=True).splitlines()))
                append(out/'GPU_TELEMETRY.jsonl',dict(monotonic_s=time.monotonic(),PID=os.getpid(),GPU=dict(zip(fields.split(','),(v.strip()for v in values),strict=True))))
        except Exception as exc:
            append(out/'GPU_TELEMETRY.jsonl',dict(monotonic_s=time.monotonic(),unavailable=str(exc)))
        stop.wait(1.)

def fresh_inputs(root):
    from v92_perf_kernels import Prefetch,make_preprocess
    import jax
    data=load_data(root);prepare=make_preprocess();prepared=[];read=[]
    pipe=Prefetch(data,[250,251,252],depth=2)
    try:
        for step,payload,indices in pipe:
            clock=time.monotonic();inputs,drop=prepare(jax.device_put(payload));jax.block_until_ready(inputs)
            # .lower() reconstructs abstract ArgInfo leaves. A jaxtyping-
            # checked Observation dataclass rejects those non-array carriers.
            # Transport a plain array PyTree and recreate Observation INSIDE
            # traced model code; no runtime type-check bypass is used.
            obs,*rest=inputs;prepared.append((dataclasses.asdict(obs),*rest));read.append(dict(step=step,rows=indices.tolist(),keys_sha256=hashlib.sha256(payload['keys'].tobytes()).hexdigest(),
                actual_noise_sha256=hashlib.sha256(np.asarray(inputs[3]).tobytes()).hexdigest(),actual_tau_sha256=hashlib.sha256(np.asarray(inputs[4]).tobytes()).hexdigest(),
                drop_state=np.asarray(drop).tolist(),host_to_ready_preprocess_seconds=time.monotonic()-clock))
    finally:pipe.close()
    return data,prepared,read

def invocation(out,compiled,active,frozen,opt,ema,inputs,step,label):
    import jax
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',phase='ENGINEERING_PERFORMANCE',label=label,logical_step=step,optimizer='ADAMW_SINGLE_GLOBAL_BATCH64',PID=os.getpid()))
    clock=time.monotonic();active,opt,ema,metrics=compiled(active,frozen,opt,ema,inputs);jax.block_until_ready((active,opt,ema))
    assert bool(metrics['all_finite'])and all(float(v)>0 for v in metrics['group_gradient_norms'].values())
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='COMPLETE',label=label,logical_step=step,PID=os.getpid(),wall_s=time.monotonic()-clock,
        loss=float(metrics['loss']),gradient_norm=float(metrics['gradient_norm']),group_gradient_norms={k:float(v)for k,v in metrics['group_gradient_norms'].items()}))
    return active,opt,ema,metrics

def run(root,out,mode):
    import jax,jax.numpy as jnp
    from v92_perf_kernels import make_gradient,make_update
    from v91_sla_single_task import loss_and_grad,aggregate
    from hopper_pbs import native
    assert os.getuid()==22182 and jax.default_backend()=='gpu'and len(jax.devices())==1
    binding=json.loads((out/'BINDING.json').read_bytes());binding_sha=sha(out/'BINDING.json')
    assert binding['scope']=='V92_F_PERF_REAL_ENGINEERING6_MAX1H'and binding['engineering_updates_max']==6
    job=native(os.environ['PBS_JOBID']);assert job['job_state']=='R'and job['Job_Owner'].split('@')[0]=='e1192548'
    producer=root/'F2-FORMAL-0000-0250-01';prior=native('740019.hopper-m-02');assert prior['job_state']=='F'and prior['Exit_status']==0
    parent=producer/'STEP0250';parent_binding=sha(producer/'BINDING.json');assert sha(parent/'COMPLETE.json')==binding['parent_complete_sha256']
    stop=threading.Event();watch=threading.Thread(target=model_telemetry,args=(out,stop),daemon=True);watch.start()
    tx=optimizer()
    try:
        if mode=='cold':
            graph,state,_=restore(out/'STEP0252',binding_sha);frozen=state['frozen'];expected=json.loads((out/'NEXT_WITNESS.json').read_bytes())
            data,inputs,reads=fresh_inputs(root);assert digest_tree(frozen)==expected['frozen_sha256']
            fast=make_update(graph,tx,expected['microbatch'])
            active,opt,ema,result=invocation(out,fast,state['parameters'],frozen,state['optimizer'],state['ema'],inputs[2],252,'COLD_RESTORED_NEXT')
            comparisons=dict(parameters=digest_tree(active)==expected['parameters_sha256'],optimizer=digest_tree(opt)==expected['optimizer_sha256'],EMA=digest_tree(ema)==expected['EMA_sha256'],loss=float(result['loss'])==expected['loss'])
            assert all(comparisons.values()),comparisons
            ledger=[json.loads(s)for s in(out/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
            assert sum(x['kind']=='START'for x in ledger)==6 and sum(x['kind']=='COMPLETE'for x in ledger)==6
            write(out/'QUALIFICATION.json',dict(status='REAL_PERF6_COLD_NEXT_PASS_REQUIRES_SEPARATE_SCIENTIFIC_ADMISSION',job=os.environ['PBS_JOBID'],
                actual_engineering_updates=6,formal_updates=0,microbatch=expected['microbatch'],next_comparisons=comparisons,
                no_formal_parent_changed=True,physics_ticks=0,automatic_continuation=False,
                full_HOLD_action_decode_check='REQUIRED_SEPARATE_DEPLOYMENT_CHECK_BEFORE_FORMAL_RELEASE',
                formal_release_allowed=False))
            return
        graph,state,_=restore(parent,parent_binding);active=state['parameters'];frozen=state['frozen'];opt=state['optimizer'];ema=state['ema'];frozen_sha=digest_tree(frozen)
        write(out/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],PID=os.getpid(),devices=[str(x)for x in jax.devices()],memory_stats=jax.devices()[0].memory_stats(),
            parameter_dtypes=sorted({str(x.dtype)for x in jax.tree.leaves(active)}),frozen_dtypes=sorted({str(x.dtype)for x in jax.tree.leaves(frozen)})))
        data,inputs,reads=fresh_inputs(root);write(out/'REAL_BATCHES.json',dict(rows=reads,steps=[250,251,252],new_sampler=False))
        # Read original same-shape micro8 gradients: no optimizer calls here.
        lossfn=loss_and_grad(graph);baseline=[];times=[]
        compile_started=time.monotonic();warm_values=jax.tree.map(lambda x:x[:8],inputs[0])
        warm=lossfn(active,frozen,*warm_values);jax.block_until_ready(warm);original_compile_warm_s=time.monotonic()-compile_started;del warm,warm_values
        for values in inputs:
            clock=time.monotonic();pieces=[];losses=[]
            for begin in range(0,64,8):
                part=jax.tree.map(lambda x:x[begin:begin+8],values)
                (loss,_),gradient=lossfn(active,frozen,*part);loss.block_until_ready();pieces.append((8,gradient));losses.append(float(loss))
            gradient=aggregate(pieces);jax.block_until_ready(gradient);times.append(time.monotonic()-clock)
            baseline.append((jax.tree.map(lambda x:np.asarray(x),gradient),float(np.mean(losses))))
            del pieces,gradient
        write(out/'ORIGINAL8_GRAD_ONLY.json',dict(times=times,compile_and_warmup_seconds=original_compile_warm_s,
            first_includes_compile=False,preprocessing_excluded_from_grad_only_comparison=True,actual_optimizer_updates=0))
        results=[]
        # Memory analysis is advisory; stop a configuration before execution if
        # its compiler bound plus live state would exceed85% physical HBM.
        physical_total=None
        for line in (out/'GPU_TELEMETRY.jsonl').read_text().splitlines():
            v=json.loads(line)
            if 'GPU'in v:physical_total=float(v['GPU']['memory.total'])*1024**2
        assert physical_total is not None
        for micro in(8,16,32,64):
            function=make_gradient(graph,micro);clock=time.monotonic();compiled=function.lower(active,frozen,inputs[0]).compile();compile_s=time.monotonic()-clock
            stats=compiled.memory_analysis();allocation=dict(temp=stats.temp_size_in_bytes,arguments=stats.argument_size_in_bytes,outputs=stats.output_size_in_bytes,aliases=stats.alias_size_in_bytes)
            bound=sum(allocation[k]for k in('temp','arguments','outputs'))-allocation['aliases']
            live_stats=jax.devices()[0].memory_stats();live=int(live_stats.get('bytes_in_use',0))
            # Add only temporary/output needs to actual live buffers: model,
            # optimizer and EMA already occur in live; don't double count args.
            live_bound=live+allocation['temp']+allocation['outputs']-allocation['aliases']
            if max(bound,live_bound)>.85*physical_total:
                results.append(dict(microbatch=micro,status='SKIPPED_COMPILED_MEMORY_BOUND_EXCEEDS85PCT_HBM',memory=allocation,bound=bound,live_bound=live_bound));continue
            hlo=compiled.as_text();(out/f'MICRO{micro}_HLO.txt').open('x').write(hlo)
            # Separate warmup from at least3 already-compiled real batches.
            warm=compiled(active,frozen,inputs[0]);jax.block_until_ready(warm);del warm;timings=[];comparisons=[]
            for index,values in enumerate(inputs):
                clock=time.monotonic();gradient,loss=compiled(active,frozen,values);jax.block_until_ready((gradient,loss));timings.append(time.monotonic()-clock)
                assert np.isfinite(float(loss));comparison=tree_compare(baseline[index][0],gradient);comparison['loss_relative_difference']=abs(float(loss)-baseline[index][1])/(abs(baseline[index][1])+1e-30);comparisons.append(comparison)
            results.append(dict(microbatch=micro,status='REAL_GRAD_ONLY3_COMPLETE',compile_seconds=compile_s,seconds=timings,p50_seconds=statistics.median(timings),p95_seconds=float(np.percentile(timings,95)),
                samples_per_second=64/statistics.median(timings),memory=allocation,device_memory_stats=jax.devices()[0].memory_stats(),comparisons=comparisons,
                all_forward_backward_finite=True,actual_optimizer_updates=0,HLO_sha256=sha(out/f'MICRO{micro}_HLO.txt'),
                HLO_BF16_mentions=hlo.count('bf16'),HLO_FP32_mentions=hlo.count('f32'),HLO_dot_mentions=hlo.count('dot'),
                HLO_counts_not_tensor_core_efficiency_measure=True))
            write(out/f'MICRO{micro}_ACTUAL.json',results[-1]);print('PERF_GRAD_ONLY',micro,timings,flush=True)
            if micro==32:
                # One extra grad-only profile, excluded from steady timings
                # and from optimizer-call accounting. CUPTI may be unavailable.
                trace_started=False
                try:
                    jax.profiler.start_trace(str(out/'JAX_TRACE_MICRO32'));trace_started=True
                    with jax.profiler.StepTraceAnnotation('F_PERF_REAL_GRAD_ONLY',step_num=250):
                        profiled=compiled(active,frozen,inputs[0]);jax.block_until_ready(profiled);del profiled
                    jax.profiler.stop_trace();trace_started=False
                    write(out/'OPERATOR_PROFILE.json',dict(status='JAX_TRACE_CAPTURED_REQUIRES_KERNEL_TIMELINE_ANALYSIS',
                        additional_grad_only_calls=1,additional_optimizer_updates=0,trace_files=[str(p.relative_to(out))for p in(out/'JAX_TRACE_MICRO32').rglob('*')if p.is_file()]))
                except Exception as exc:
                    if trace_started:
                        try:jax.profiler.stop_trace()
                        except Exception:pass
                    write(out/'OPERATOR_PROFILE.json',dict(status='GPU_TRACE_UNAVAILABLE',error=str(exc),optimizer_updates=0))
        write(out/'GRAD_BENCHMARK.json',dict(results=results,actual_optimizer_updates=0,grad_only_is_not_training=True))
        eligible=[r for r in results if r['status']=='REAL_GRAD_ONLY3_COMPLETE'and all(c['cosine']>.99 and c['relative_L2']<.05 for c in r['comparisons'])]
        assert eligible,'No reliable matching numerical direction; retain original8'
        selected=min(eligible,key=lambda r:r['p50_seconds'])['microbatch'];write(out/'SELECTION.json',dict(microbatch=selected,scope='ENGINEERING_ONLY_NOT_FORMAL_RELEASE',registry=binding['performance_registry_sha256']))
        #1 actual original update, then1 matched compiled update from same250.
        old_a,old_o,old_e,old_result=step_once(out,graph,active,frozen,opt,ema,tx,data,250,'ENGINEERING_PERFORMANCE_BASELINE')
        fast=make_update(graph,tx,selected)
        new_a,new_o,new_e,new_result=invocation(out,fast,active,frozen,opt,ema,inputs[0],250,'MATCHED_FAST_FROM250')
        write(out/'MATCHED_UPDATE.json',dict(parameters=tree_compare(old_a,new_a),optimizer=tree_compare(old_o,new_o),EMA=tree_compare(old_e,new_e),
            original_loss=old_result['loss'],new_loss=float(new_result['loss']),not_bitwise_claim=True))
        del old_a,old_o,old_e,new_a,new_o,new_e
        #2 new actual fast updates, then a full checkpoint with exact cursor252.
        for i in range(2):active,opt,ema,_=invocation(out,fast,active,frozen,opt,ema,inputs[i],250+i,'FAST_SAVE_SEQUENCE')
        assert digest_tree(frozen)==frozen_sha
        save(out/'STEP0252',graph,active,frozen,opt,ema,252,binding_sha)
        active,opt,ema,result=invocation(out,fast,active,frozen,opt,ema,inputs[2],252,'FAST_REFERENCE_NEXT')
        write(out/'NEXT_WITNESS.json',dict(microbatch=selected,parameters_sha256=digest_tree(active),optimizer_sha256=digest_tree(opt),EMA_sha256=digest_tree(ema),loss=float(result['loss']),frozen_sha256=frozen_sha))
        stop.set();watch.join(timeout=3)
        os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__)),'cold',str(root),str(out)])
    finally:stop.set();watch.join(timeout=3)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','cold'));p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    try:run(a.root,a.output,a.mode)
    except BaseException as exc:
        if a.output.exists()and not(a.output/'FAILURE.json').exists():write(a.output/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),actual_updates_from_ledger=True,do_not_duplicate_unknown=True))
        raise
