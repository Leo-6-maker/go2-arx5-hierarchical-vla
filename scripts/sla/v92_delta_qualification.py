"""One existing-PBS F4 qualification, at most8 engineering applies, formal0."""
import argparse,gc,json,os,sys,threading,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_fast_worker import load_data,optimizer,save,restore,digest_tree
from v92_delta_training import load_aux,make_inputs,update_function,step,sampler_parity
from v92_perf_r2_worker import clone,separate


def run(root,out,mode):
    import jax
    from hopper_pbs import native
    from v91_sla_single_task import init_official
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from v92_perf_worker import model_telemetry
    assert os.getuid()==22182 and jax.default_backend()=='gpu'and len(jax.devices())==1
    assert time.time()+3600<1796445712,'Insufficient time before the original project deadline'
    assert native(os.environ['PBS_JOBID'])['job_state']=='R'
    binding=out/'BINDING.json';b=json.loads(binding.read_bytes());bsha=sha(binding)
    assert b['scope']=='V92_F4_PHYSICAL_DELTA_QUALIFICATION_MAX8_NO_FORMAL'
    assert b['engineering_updates_max']==8 and b['formal_updates']==0
    jax.config.update('jax_default_matmul_precision',None)
    jax.config.update('jax_compilation_cache_dir',str(out/'PRIVATE_JAX_CACHE'))
    data=load_data(root);aux=load_aux(root);tx=optimizer()
    q=json.loads((root/'F0/PACKAGE/STATISTICS.json').read_bytes())['roles']['actions']
    quantiles=Quantiles(q['q01'],q['q99'])
    inputs=[];evidence=[]
    for s in range(3):
        i,e=make_inputs(data,aux,s);inputs.append(i);evidence.append(e)
    stop=threading.Event();watch=threading.Thread(target=model_telemetry,args=(out,stop),daemon=True);watch.start()
    try:
        if mode=='cold':
            checks={}
            for arm,coefficient in [('CONTROL',0.),('TREATMENT',.1)]:
                folder=out/arm;graph,state,_=restore(folder/'STEP0002',bsha)
                expected=json.loads((folder/'NEXT_WITNESS.json').read_bytes())
                separate(state['parameters'],state['optimizer'],state['ema'],state['frozen'])
                fn=update_function(graph,tx,quantiles,coefficient)
                p,o,e,result=step(folder,fn,state['parameters'],state['frozen'],state['optimizer'],state['ema'],
                    inputs[2],evidence[2],2,'COLD_NEXT',coefficient)
                compare=dict(parameters=digest_tree(p)==expected['parameters'],optimizer=digest_tree(o)==expected['optimizer'],
                    EMA=digest_tree(e)==expected['EMA'],loss=result['loss']==expected['loss'],
                    frozen=digest_tree(state['frozen'])==expected['frozen'])
                assert all(compare.values()),(arm,compare)
                checks[arm]=compare
                del state,p,o,e,fn;gc.collect()
            ledgers=[]
            for arm in('CONTROL','TREATMENT'):
                rows=[json.loads(x)for x in(out/arm/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
                assert sum(x['kind']=='START'for x in rows)==sum(x['kind']=='COMPLETE'for x in rows)==4
                ledgers+=rows
            write(out/'QUALIFICATION.json',dict(status='F4_REAL8_BOTH_ARMS_SAMPLER_PARITY_FULL_COLD_NEXT_PASS',
                job=os.environ['PBS_JOBID'],actual_engineering_updates=8,formal_updates=0,
                cold_checks=checks,sampler_parity=json.loads((out/'SAMPLER_PARITY.json').read_bytes()),
                frozen_bytes_unchanged=True,initial_parent='OFFICIAL_SLA_BASE_NEW_ADAM_EMA',
                engineering_weights_never_formal_parent=True,ordinary_provider_unchanged=True,
                physics_ticks=0,automatic_formal_submission=False,binding_SHA256=bsha,
                raw_checkpoints={arm:sha(out/arm/'STEP0002/COMPLETE.json')for arm in('CONTROL','TREATMENT')},
                sampler_generation_calls=2,sampler_trajectory_visits=8))
            print('F4_QUALIFICATION_PASS',flush=True);return
        proof=json.loads((root/'ASSET_SITE_READY.json').read_bytes())
        identity=dict(repo='haofuly/SLA_base',revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',verified_destination_root=proof['model_root'])
        graph,p0,frozen,ancestry=init_official(Path(proof['model_root'])/'params',identity)
        write(out/'INITIALIZATION.json',ancestry)
        initial=digest_tree(p0);frozen_sha=digest_tree(frozen)
        write(out/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],PID=os.getpid(),initial_parameters=initial,
            frozen=frozen_sha,device=str(jax.devices()[0]),memory_stats=jax.devices()[0].memory_stats(),
            default_precision=jax.config.jax_default_matmul_precision,JAX=jax.__version__))
        # Record both real forward generations before any optimizer START.
        write(out/'SAMPLER_CALLS_START.json',dict(calls_max=2,trajectory_visits_max=8,PID=os.getpid()))
        parity=sampler_parity(graph,p0,frozen,inputs[0],quantiles,out/'SAMPLER_PARITY_OUTPUTS.npz')
        write(out/'SAMPLER_PARITY.json',parity);assert parity['physical_parity_pass'],parity
        reference=None
        for arm,coefficient in [('CONTROL',0.),('TREATMENT',.1)]:
            folder=out/arm;folder.mkdir(mode=0o700)
            p=clone(p0);o=clone(tx.init(p));e=clone(p0);separate(p,o,e,frozen)
            assert digest_tree(p)==initial
            fn=update_function(graph,tx,quantiles,coefficient)
            clock=time.monotonic();fn=fn.lower(p,frozen,o,e,inputs[0]).compile()
            memory=fn.memory_analysis();stats=jax.devices()[0].memory_stats()
            bound=stats['bytes_in_use']+memory.temp_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
            write(folder/'COMPILE.json',dict(seconds=time.monotonic()-clock,memory_bound=bound,
                memory_limit=stats['bytes_limit'],coefficient=coefficient))
            assert bound<=stats['bytes_limit'],'Combined compile bound exceeds allocated pool; no update started'
            for s in range(2):p,o,e,_=step(folder,fn,p,frozen,o,e,inputs[s],evidence[s],s,'ENGINEERING',coefficient)
            assert digest_tree(frozen)==frozen_sha
            save(folder/'STEP0002',graph,p,frozen,o,e,2,bsha,frozen_reference=reference)
            if reference is None:reference=folder/'STEP0002'
            p,o,e,result=step(folder,fn,p,frozen,o,e,inputs[2],evidence[2],2,'REFERENCE_NEXT',coefficient)
            write(folder/'NEXT_WITNESS.json',dict(parameters=digest_tree(p),optimizer=digest_tree(o),EMA=digest_tree(e),
                loss=result['loss'],frozen=frozen_sha,coefficient=coefficient,checkpoint=sha(folder/'STEP0002/COMPLETE.json')))
            del p,o,e,fn;gc.collect()
        stop.set();watch.join(timeout=3)
        os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__)),'cold',str(root),str(out)])
    finally:stop.set();watch.join(timeout=3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','cold'))
    p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    try:run(a.root,a.output,a.mode)
    except BaseException as exc:
        if a.output.exists()and not(a.output/'FAILURE.json').exists():write(a.output/'FAILURE.json',dict(
            error_type=type(exc).__name__,error=str(exc),optimizer_ledger_start_without_completion_not_assumed_zero=True,
            engineering_updates_max=8,formal_updates=0,physics_ticks=0))
        raise
