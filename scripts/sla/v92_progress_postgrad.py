"""Read-only separate FM/aux gradients at fixed100/250, no optimizer creation."""
import argparse,gc,json,os,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_fast_worker import load_data,restore,digest_tree,append
from v92_progress import make_inputs,load_aux,make_aux_gradient


def run(root,out):
    import jax,jax.numpy as jnp
    from hopper_pbs import native
    from v92_perf_kernels import make_gradient
    from v92_progress_qualification import tree_dot
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    assert os.getuid()==22182 and jax.default_backend()=='gpu'and len(jax.devices())==1
    job=native(os.environ['PBS_JOBID']);assert job['job_state']=='R'and job['Job_Owner'].split('@')[0]=='e1192548'
    spec=json.loads((out/'BINDING.json').read_bytes());assert spec['scope']=='F5_POSTTRAIN_READONLY_SEPARATE_GRADIENTS_30_CALLS_ZERO_APPLIES'
    jax.config.update('jax_default_matmul_precision',None);jax.config.update('jax_compilation_cache_dir',str(out/'PRIVATE_JAX_CACHE'))
    data=load_data(root);aux=load_aux(root);stats=json.loads((root/'F0/PACKAGE/STATISTICS.json').read_bytes())['roles']['actions'];q=Quantiles(stats['q01'],stats['q99'])
    proof=json.loads((root/'F5_PROGRESS_DATA/ACTUAL.json').read_bytes());banks=proof['calibration_banks'][:2];assert banks==[382,527]
    inputs=[make_inputs(data,aux,s)for s in banks];results=[]
    normdot=jax.jit(lambda a,b:(jnp.sqrt(tree_dot(a,a)),jnp.sqrt(tree_dot(b,b)),tree_dot(a,b),jnp.sqrt(tree_dot(jax.tree.map(lambda x,y:x+y,a,b),jax.tree.map(lambda x,y:x+y,a,b)))))
    start=time.monotonic()
    for role,step in [('CONTROL',250),('F5',100),('F5',250)]:
        folder=root/('F4-CONTROL-FORMAL-0000-0250-01'if role=='CONTROL'else'F5-TREATMENT-FORMAL-0000-0250-01')
        checkpoint=folder/f'STEP{step:04d}';graph,state,receipt=restore(checkpoint,sha(folder/'BINDING.json'))
        p,f=state['parameters'],state['frozen'];del state;gc.collect()
        before=digest_tree(p);frozen=digest_tree(f);fm=make_gradient(graph,64);other=make_aux_gradient(graph,q)
        for bank,(x,evidence)in zip(banks,inputs,strict=True):
            append(out/'MODEL_CALLS.jsonl',dict(kind='START',role=role,step=step,bank=bank,FM_backward=1,aux_group_backward=4,optimizer_updates=0))
            g,loss=fm(p,f,x['fm']);a,progress,detail=other(p,f,x['aux']);jax.block_until_ready((g,a,loss,progress,detail))
            values=list(map(float,normdot(g,a)));groups={}
            for key in g:
                v=list(map(float,normdot(g[key],a[key])));groups[key]=dict(FM_norm=v[0],aux_norm=v[1],dot=v[2],combined_norm=v[3],
                    ratio=v[1]/v[0]if v[0]else None,cosine=v[2]/v[0]/v[1]if v[0]and v[1]else None)
            finite=bool(np.isfinite([*values,float(loss),float(progress)]).all())
            result=dict(role=role,step=step,bank=bank,FM=float(loss),progress=float(progress),FM_norm=values[0],aux_norm=values[1],dot=values[2],combined_norm=values[3],
                weighted_ratio_lambda1=values[1]/values[0]if values[0]else None,cosine=values[2]/values[0]/values[1]if values[0]and values[1]else None,
                hypothetical_original_global_clip_multiplier=min(1.,1./values[3])if values[3]>0 else 1.,groups=groups,
                eligible=int(np.asarray(detail['valid']).sum()),saturated=int(np.asarray(detail['saturated']).sum()),all_finite=finite,evidence=evidence)
            assert finite,'Read-only gradient nonfinite; preserve START and failure'
            results.append(result);append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',role=role,step=step,bank=bank,FM_backward=1,aux_group_backward=4,optimizer_updates=0))
            write(out/f'{role}_{step:04d}_{bank}.json',result);print('F5_POSTTRAIN_GRADIENT',json.dumps({k:result[k]for k in ('role','step','bank','FM_norm','aux_norm','weighted_ratio_lambda1','cosine','combined_norm')}),flush=True)
            del g,a,detail;gc.collect()
        assert digest_tree(p)==before and digest_tree(f)==frozen
        del p,f,graph,fm,other;gc.collect();jax.clear_caches()
    rows=[json.loads(x)for x in(out/'MODEL_CALLS.jsonl').read_text().splitlines()]
    assert sum(x['kind']=='START'for x in rows)==sum(x['kind']=='COMPLETE'for x in rows)==6
    write(out/'ACTUAL.json',dict(status='F5_POSTTRAIN_SEPARATE_FM_AUX_GRADIENT30_READONLY_COMPLETE',job=os.environ['PBS_JOBID'],results=results,
        new_forward_backward_model_calls=30,logical_batches=6,actual_optimizer_updates=0,optimizer_constructed=False,
        loaded_Adam_EMA_from_full_checkpoint_only_for_verified_reader_then_discarded_not_applied=True,
        raw_parameters_and_frozen_fingerprints_unchanged=True,original_FM64_aux16_GROUP4_same_noise_masks=True,
        training_only_calibration_not_task_success=True,no_lambda_retuning_or_new_training=True,physics_ticks=0,
        source_SHA256=sha(Path(__file__)),wall_seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    try:run(args.root,args.output)
    except BaseException as exc:
        if args.output.exists()and not(args.output/'FAILURE.json').exists():write(args.output/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),
            preserve_unknown_MODEL_START=True,actual_optimizer_updates=0,physics_ticks=0,no_automatic_retry=True))
        raise
