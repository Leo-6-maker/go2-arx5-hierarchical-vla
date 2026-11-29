"""One preregistered fresh-base F4 formal0->250 segment, no auto continuation."""
import argparse,ast,gc,hashlib,json,os,threading,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_fast_worker import load_data,optimizer,save,digest_tree,append
from v92_delta_training import load_aux,make_inputs,update_function,step
from v92_perf_kernels import Prefetch
from v92_perf_r2_worker import clone,separate


def function_hashes(path):
    source=Path(path).read_text();tree=ast.parse(source)
    return {node.name:hashlib.sha256(ast.get_source_segment(source,node).encode()).hexdigest()
            for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}


def run(root,out):
    import jax
    from hopper_pbs import native
    from v91_sla_single_task import init_official
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from v92_perf_worker import model_telemetry
    assert os.getuid()==22182 and jax.default_backend()=='gpu'and len(jax.devices())==1
    current=native(os.environ['PBS_JOBID']);assert current['job_state']=='R'and current['Job_Owner'].split('@')[0]=='e1192548'
    binding=out/'BINDING.json';b=json.loads(binding.read_bytes());bsha=sha(binding)
    assert b['scope']=='V92_F4_FRESH_BASE_MATCHED_FORMAL0_TO250'and b['start_step']==0 and b['end_step']==250
    coefficient=b['coefficient'];assert coefficient in(0.,.1)
    assert time.time()+b['budget_seconds']<1796445712
    qualification=Path(b['qualification']['path']);assert sha(qualification)==b['qualification']['SHA256']
    q=json.loads(qualification.read_bytes())
    assert q['status']=='F4_REAL8_BOTH_ARMS_SAMPLER_PARITY_FULL_COLD_NEXT_PASS'and q['actual_engineering_updates']==8
    assert all(all(c.values())for c in q['cold_checks'].values())
    jax.config.update('jax_default_matmul_precision',None)
    jax.config.update('jax_compilation_cache_dir',str(out/'PRIVATE_JAX_CACHE'))
    run_clock=time.monotonic();data=load_data(root);aux=load_aux(root);tx=optimizer()
    stats=json.loads((root/'F0/PACKAGE/STATISTICS.json').read_bytes())['roles']['actions'];quantiles=Quantiles(stats['q01'],stats['q99'])
    stop=threading.Event();watch=threading.Thread(target=model_telemetry,args=(out,stop),daemon=True);watch.start()
    pipe=None
    try:
        proof=json.loads((root/'ASSET_SITE_READY.json').read_bytes())
        identity=dict(repo='haofuly/SLA_base',revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',verified_destination_root=proof['model_root'])
        graph,p,frozen,ancestry=init_official(Path(proof['model_root'])/'params',identity)
        initial=json.loads((qualification.parent/'GPU_STARTED.json').read_bytes())
        assert digest_tree(p)==initial['initial_parameters']and digest_tree(frozen)==initial['frozen']
        frozen_sha=initial['frozen'];write(out/'INITIALIZATION.json',ancestry)
        p=clone(p);opt=clone(tx.init(p));ema=clone(p);separate(p,opt,ema,frozen)
        write(out/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],PID=os.getpid(),coefficient=coefficient,
            initial_parameters=initial['initial_parameters'],frozen=frozen_sha,new_official_base_and_Adam_EMA=True,
            qualification_weights_loaded=False,formal_updates=0,memory_stats=jax.devices()[0].memory_stats()))
        save(out/'STEP0000',graph,p,frozen,opt,ema,0,bsha)
        pipe=Prefetch(data,range(250),depth=2)
        fn=update_function(graph,tx,quantiles,coefficient);compiled=None;times=[]
        for logical in range(250):
            clock=time.monotonic();observed,payload,rows=next(pipe);assert observed==logical
            inputs,evidence=make_inputs(data,aux,logical,(payload,rows))
            if compiled is None:
                compile_clock=time.monotonic();compiled=fn.lower(p,frozen,opt,ema,inputs).compile()
                memory=compiled.memory_analysis();device=jax.devices()[0].memory_stats()
                bound=device['bytes_in_use']+memory.temp_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
                write(out/'COMPILE.json',dict(seconds=time.monotonic()-compile_clock,memory_bound=bound,memory_limit=device['bytes_limit']))
                assert bound<=device['bytes_limit']
                # First update timing excludes compile; remaining timings
                # include prefetch wait and the complete input/update path.
                clock=time.monotonic()
            p,opt,ema,result=step(out,compiled,p,frozen,opt,ema,inputs,evidence,logical,'FORMAL',coefficient)
            elapsed=time.monotonic()-clock;times.append(elapsed)
            append(out/'PERFORMANCE.jsonl',dict(logical_step=logical,seconds=elapsed,
                first_step_excludes_input_compile=logical==0,other_steps_include='PREFETCH_WAIT_H2D_PREPROCESS_UPDATE_FINITE_RNG_LOG',
                checkpoint_save_excluded=True,coefficient=coefficient))
            del inputs,payload,rows
            if logical+1 in(100,250):
                assert digest_tree(frozen)==frozen_sha
                save_clock=time.monotonic()
                seal=save(out/f'STEP{logical+1:04d}',graph,p,frozen,opt,ema,logical+1,bsha,frozen_reference=out/'STEP0000')
                write(out/f'STEP{logical+1:04d}_SEALED.json',dict(step=logical+1,checkpoint_SHA256=seal,job=os.environ['PBS_JOBID'],
                    actual_formal_updates=logical+1,actual_FM_visits=64*(logical+1),
                    actual_auxiliary_trajectory_visits=4*(logical+1)if coefficient else 0,
                    repeated_existing20_episodes=True,frozen_bytes_unchanged=True,coefficient=coefficient,
                    raw_EMA_Adam_complete=True,no_task_success_claim=True,save_seconds=time.monotonic()-save_clock))
                print('F4_FORMAL_ENDPOINT_SEALED',b['arm'],logical+1,seal,flush=True)
        ledger=[json.loads(x)for x in(out/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
        done=[x for x in ledger if x['kind']=='COMPLETE']
        assert len(done)==250==sum(x['kind']=='START'for x in ledger)and[x['logical_step']for x in done]==list(range(250))
        write(out/'TERMINAL.json',dict(status='F4_MATCHED_ARM_FORMAL250_COMPLETE_NOT_NATIVE_ADMISSION',job=os.environ['PBS_JOBID'],
            arm=b['arm'],coefficient=coefficient,actual_formal_updates=250,actual_FM_visits=16000,
            actual_auxiliary_trajectory_visits=1000 if coefficient else 0,
            checkpoint_SHA256=sha(out/'STEP0250/COMPLETE.json'),fresh_official_base_not_qualification_state=True,
            post_first_update_end_to_end_median_s=float(np.median(times[1:])),physics_ticks=0,
            wall_including_data_model_init_compile_saves_seconds=time.monotonic()-run_clock,
            automatic_continuation=False,remaining_paired_extension_requires_original_science_gate=True))
    finally:
        if pipe is not None:pipe.close()
        stop.set();watch.join(timeout=3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    try:run(a.root,a.output)
    except BaseException as exc:
        if a.output.exists()and not(a.output/'FAILURE.json').exists():write(a.output/'FAILURE.json',dict(error_type=type(exc).__name__,
            error=str(exc),preserve_started_update_ledger=True,no_automatic_retry=True,physics_ticks=0))
        raise
