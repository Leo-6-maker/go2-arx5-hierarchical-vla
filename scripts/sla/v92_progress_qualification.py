"""F5 finite real H200 gradient/calibration, Control replay and cold qualification."""
import argparse,gc,json,os,sys,threading,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_fast_worker import load_data,optimizer,save,restore,digest_tree,append
from v92_perf_r2_worker import clone,separate
from v92_progress import PLAN,load_aux,make_inputs,make_aux_gradient,update_function,step


def tree_dot(a,b):
    import jax,jax.numpy as jnp
    return sum(jnp.vdot(x.astype(jnp.float32),y.astype(jnp.float32))for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True))


def compile_bound(fn,p,f,o,e,inputs,out):
    import jax
    start=time.monotonic();compiled=fn.lower(p,f,o,e,inputs).compile();memory=compiled.memory_analysis();device=jax.devices()[0].memory_stats()
    bound=device['bytes_in_use']+memory.temp_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
    write(out,dict(seconds=time.monotonic()-start,memory_bound=bound,memory_limit=device['bytes_limit']))
    assert bound<=device['bytes_limit'],'Qualified full graph does not fit actual pool'
    return compiled


def run(root,out,mode):
    import jax,jax.numpy as jnp,optax
    from hopper_pbs import native
    from v91_sla_single_task import init_official
    from v92_perf_kernels import make_gradient
    from v92_delta_training import sampler_parity
    from v92_perf_worker import model_telemetry
    from v9_math import clip_global
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    assert os.getuid()==22182 and jax.default_backend()=='gpu'and len(jax.devices())==1 and 'H200'in jax.devices()[0].device_kind
    job=native(os.environ['PBS_JOBID']);assert job['job_state']=='R'and job['Job_Owner'].split('@')[0]=='e1192548'
    binding=out/'BINDING.json';b=json.loads(binding.read_bytes());bsha=sha(binding)
    assert b['F5_plan']==PLAN and b['engineering_updates_max']==10 and b['formal_updates']==0
    assert time.time()+b['budget_seconds']<1796445712
    jax.config.update('jax_default_matmul_precision',None);jax.config.update('jax_compilation_cache_dir',str(out/'PRIVATE_JAX_CACHE'))
    data=load_data(root);aux=load_aux(root);tx=optimizer()
    q=json.loads((root/'F0/PACKAGE/STATISTICS.json').read_bytes())['roles']['actions'];quantiles=Quantiles(q['q01'],q['q99'])
    proof=json.loads((root/'F5_PROGRESS_DATA/ACTUAL.json').read_bytes());inputs=[];evidence=[]
    for s in range(3):i,e=make_inputs(data,aux,s);inputs.append(i);evidence.append(e)
    stop=threading.Event();watch=threading.Thread(target=model_telemetry,args=(out,stop),daemon=True);watch.start()
    try:
        if mode=='cold':
            coefficient=json.loads((out/'SELECTED_LAMBDA_ACTUAL.json').read_bytes())['selected_lambda']
            folder=out/'TREATMENT';graph,state,_=restore(folder/'STEP0002',bsha)
            expected=json.loads((folder/'NEXT_WITNESS.json').read_bytes());separate(state['parameters'],state['optimizer'],state['ema'],state['frozen'])
            fn=update_function(graph,tx,quantiles,coefficient)
            p,o,e,result=step(folder,fn,state['parameters'],state['frozen'],state['optimizer'],state['ema'],inputs[2],evidence[2],2,'COLD_NEXT',coefficient)
            checks=dict(parameters=digest_tree(p)==expected['parameters'],optimizer=digest_tree(o)==expected['optimizer'],
                EMA=digest_tree(e)==expected['EMA'],loss=result['loss']==expected['loss'],frozen=digest_tree(state['frozen'])==expected['frozen'])
            assert all(checks.values()),checks
            rows=[json.loads(line)for path in out.rglob('OPTIMIZER_INVOCATIONS.jsonl')for line in path.read_text().splitlines()]
            assert sum(x['kind']=='START'for x in rows)==sum(x['kind']=='COMPLETE'for x in rows)==10
            write(out/'QUALIFICATION.json',dict(status='F5_REAL_H200_CALIBRATION_CONTROL2_AND_TREATMENT4_COLD_NEXT_PASS',
                job=os.environ['PBS_JOBID'],actual_engineering_updates=10,formal_updates=0,selected_lambda=coefficient,cold_checks=checks,
                gradient_lambda_SHA256=sha(out/'SELECTED_LAMBDA_ACTUAL.json'),control_match_SHA256=sha(out/'CONTROL_MATCH_ACTUAL.json'),
                sampler_parity=json.loads((out/'SAMPLER_PARITY.json').read_bytes()),frozen_bytes_unchanged=True,
                actual_same_configuration_provider_manifest='UNCHANGED_SAVE_INFERENCE_RAW_ABI; Core independent recovery pending',
                engineering_weights_never_formal_parent=True,binding_SHA256=bsha,checkpoint_SHA256=sha(folder/'STEP0002/COMPLETE.json'),
                read_only_model_calls=22,sampler_calls=2,calibration_FM_backward=4,calibration_aux_group_backward=16,
                original20_episodes_bank_LR_and32FM_unchanged=True,physics_ticks=0,automatic_formal_submission=False))
            print('F5_QUALIFICATION_PASS',flush=True);return
        asset=json.loads((root/'ASSET_SITE_READY.json').read_bytes())
        identity=dict(repo='haofuly/SLA_base',revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',verified_destination_root=asset['model_root'])
        graph,p0,f,ancestry=init_official(Path(asset['model_root'])/'params',identity)
        write(out/'INITIALIZATION.json',ancestry);initial=digest_tree(p0);frozen_sha=digest_tree(f)
        write(out/'GPU_STARTED.json',dict(job=os.environ['PBS_JOBID'],PID=os.getpid(),initial_parameters=initial,frozen=frozen_sha,
            device=str(jax.devices()[0]),memory_stats=jax.devices()[0].memory_stats(),JAX=jax.__version__,engineering_updates=0))
        obs,noise,prev,target,valid=inputs[0]['aux']
        parity_inputs=dict(aux=(jax.tree.map(lambda x:x[:4],obs),noise[:4],prev[:4],target[:4]))
        parity=sampler_parity(graph,p0,f,parity_inputs,quantiles,out/'SAMPLER_PARITY_OUTPUTS.npz')
        write(out/'SAMPLER_PARITY.json',parity);assert parity['physical_parity_pass'],parity
        fmgrad=make_gradient(graph,64);auxgrad=make_aux_gradient(graph,quantiles)
        summarize=jax.jit(lambda x,y:(jnp.sqrt(tree_dot(x,x)),jnp.sqrt(tree_dot(y,y)),tree_dot(x,y)))
        gradients=[];calibration=[]
        for index,bank in enumerate(proof['calibration_banks']):
            x,ev=make_inputs(data,aux,bank)
            append(out/'GRADIENT_MODEL_CALLS.jsonl',dict(kind='START',bank=bank,FM_backward=1,aux_group_backward=4))
            gm,lfm=fmgrad(p0,f,x['fm']);ga,la,detail=auxgrad(p0,f,x['aux']);jax.block_until_ready((gm,ga,lfm,la,detail))
            nfm,na,dot=map(float,summarize(gm,ga));assert nfm>0 and na>0 and np.isfinite([nfm,na,dot,float(lfm),float(la)]).all()
            group={k:dict(FM=float(summarize(gm[k],ga[k])[0]),aux=float(summarize(gm[k],ga[k])[1]),dot=float(summarize(gm[k],ga[k])[2]))for k in gm}
            assert all(v['FM']>0 and v['aux']>0 for v in group.values())
            record=dict(bank=bank,FM=float(lfm),progress=float(la),FM_norm=nfm,aux_norm=na,cosine=dot/nfm/na,groups=group,
                predicted=np.asarray(detail['predicted']).reshape(-1).tolist(),teacher=np.asarray(detail['teacher']).reshape(-1).tolist(),
                saturated=int(np.asarray(detail['saturated']).sum()),eligible=int(np.asarray(detail['valid']).sum()),evidence=ev)
            calibration.append(record);gradients.append((jax.tree.map(np.asarray,gm),jax.tree.map(np.asarray,ga)))
            append(out/'GRADIENT_MODEL_CALLS.jsonl',dict(kind='COMPLETE',bank=bank,FM_backward=1,aux_group_backward=4))
            del x,gm,ga,detail;gc.collect()
            print('F5_CALIBRATION_BATCH',json.dumps({k:record[k]for k in ('bank','FM','progress','FM_norm','aux_norm','cosine','saturated')}),flush=True)
        candidates=[]
        for coefficient in (.03,.1,.3,1.):
            ratios=[coefficient*x['aux_norm']/x['FM_norm']for x in calibration];median=float(np.median(ratios))
            candidates.append(dict(coefficient=coefficient,ratios=ratios,median=median,admissible=.1<=median<=.5 and max(ratios)<=1.))
        possible=[x for x in candidates if x['admissible']]
        write(out/'GRADIENT_CALIBRATION_ACTUAL.json',dict(batches=calibration,candidates=candidates,calibration_TRAIN_only=True))
        assert possible,'NO_REGISTERED_LAMBDA_HAS_FINITE_ALLOWED_RATIO'
        assert not all(x['cosine']<=0 for x in calibration),'SUSTAINED_FM_AUX_CONFLICT_ALL4_SEALED_BATCHES'
        chosen=min(possible,key=lambda x:(abs(x['median']-.25),x['coefficient']));coefficient=chosen['coefficient']
        write(out/'SELECTED_LAMBDA_ACTUAL.json',dict(status='SEALED_FROM_TRAIN_GRADIENT_RULE_BEFORE_FORMAL_OR_EVALUATION',selected_lambda=coefficient,
            candidate_table=candidates,calibration_banks=proof['calibration_banks'],source_SHA256=sha(Path(__file__)),no_evaluation_output_used=True))
        # Four actual independent one-step Adam probes; retained as engineering,
        # not four steps of a continuing scientific training trajectory.
        probes=out/'ADAM_PROBES';probes.mkdir(mode=0o700)
        @jax.jit
        def probe(p,gm,ga):
            g=jax.tree.map(lambda x,y:x+coefficient*y,gm,ga);g,n,m=clip_global(g,1.)
            updates,o=tx.update(g,tx.init(p),p);new=optax.apply_updates(p,updates)
            actual=jax.tree.map(lambda x,y:x-y,new,p)
            return tree_dot(updates,ga),tree_dot(actual,ga),jnp.sqrt(tree_dot(actual,actual)),n,m
        for index,(gm,ga)in enumerate(gradients):
            append(probes/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',logical_step=index,label='INDEPENDENT_ADAM_PROJECTION_PROBE'))
            values=tuple(map(float,probe(p0,jax.device_put(gm),jax.device_put(ga))))
            assert np.isfinite(values).all()
            append(probes/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='COMPLETE',logical_step=index,label='INDEPENDENT_ADAM_PROJECTION_PROBE',
                proposed_update_aux_dot=values[0],actual_parameter_change_aux_dot=values[1],actual_delta_norm=values[2],gradient_norm=values[3],clip_multiplier=values[4]))
            assert values[0]<0 and values[1]<0 and values[2]>0,'SELECTED_ADAM_UPDATE_DOES_NOT_DESCEND_AUX'
        del gradients,probe;gc.collect()
        # Exact original zero branch, two next-input updates against sealed old
        # Control STEP0002. No replay of its 250-step formal course.
        folder=out/'CONTROL';folder.mkdir(mode=0o700);p=clone(p0);o=clone(tx.init(p));e=clone(p0);separate(p,o,e,f)
        fn=update_function(graph,tx,quantiles,0.);fn=compile_bound(fn,p,f,o,e,inputs[0],folder/'COMPILE.json')
        for s in range(2):p,o,e,_=step(folder,fn,p,f,o,e,inputs[s],evidence[s],s,'LAMBDA0_CONTROL_MATCH',0.)
        old=root/'F4-DELTA-QUALIFICATION-01';_,state,_=restore(old/'CONTROL/STEP0002',sha(old/'BINDING.json'))
        checks=dict(parameters=digest_tree(p)==digest_tree(state['parameters']),optimizer=digest_tree(o)==digest_tree(state['optimizer']),
            EMA=digest_tree(e)==digest_tree(state['ema']),frozen=digest_tree(f)==digest_tree(state['frozen']))
        write(out/'CONTROL_MATCH_ACTUAL.json',dict(status='ACTUAL_ZERO_BRANCH_TWO_UPDATES_MATCH_OLD_CONTROL'if all(checks.values())else'CONTROL_REUSE_REJECTED',checks=checks,
            reference_SHA256=sha(old/'CONTROL/STEP0002/COMPLETE.json'),original_bank_and_inputs_unchanged=True,formal_control_reuse=all(checks.values())))
        assert all(checks.values()),'Register fallback matchedControl before formal if equivalence fails'
        del p,o,e,fn,state;gc.collect()
        folder=out/'TREATMENT';folder.mkdir(mode=0o700);p=clone(p0);o=clone(tx.init(p));e=clone(p0);separate(p,o,e,f)
        fn=update_function(graph,tx,quantiles,coefficient);fn=compile_bound(fn,p,f,o,e,inputs[0],folder/'COMPILE.json')
        for s in range(2):p,o,e,_=step(folder,fn,p,f,o,e,inputs[s],evidence[s],s,'ENGINEERING',coefficient)
        assert digest_tree(f)==frozen_sha;save(folder/'STEP0002',graph,p,f,o,e,2,bsha)
        p,o,e,result=step(folder,fn,p,f,o,e,inputs[2],evidence[2],2,'REFERENCE_NEXT',coefficient)
        write(folder/'NEXT_WITNESS.json',dict(parameters=digest_tree(p),optimizer=digest_tree(o),EMA=digest_tree(e),loss=result['loss'],frozen=frozen_sha))
        stop.set();watch.join(timeout=3)
        os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__)),'cold',str(root),str(out)])
    finally:stop.set();watch.join(timeout=3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','cold'));p.add_argument('root',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    try:run(args.root,args.output,args.mode)
    except BaseException as exc:
        if args.output.exists()and not(args.output/'FAILURE.json').exists():write(args.output/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),
            preserve_actual_START_COMPLETE_and_all_diagnostics=True,engineering_per_job_max=10,engineering_aggregate_cap=None,formal_updates=0,physics_ticks=0))
        raise
